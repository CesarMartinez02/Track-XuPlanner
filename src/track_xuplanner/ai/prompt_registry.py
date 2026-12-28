"""Versioned YAML Prompt Registry with schema validation and safe variable rendering."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from track_xuplanner.domain.ports import DomainError, ModelTier

_SAFE_IDENTIFIER_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_SAFE_VERSION_RE = re.compile(r"^v[0-9]+(?:\.[0-9]+)?$")
_PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


class PromptRegistryError(DomainError):
    """Raised when a versioned prompt template cannot be loaded, validated, or rendered."""


def _default_prompts_root() -> Path:
    """Locate `<repo_root>/prompts` relative to `src/track_xuplanner/ai/prompt_registry.py`."""
    return Path(__file__).resolve().parents[3] / "prompts"


class PromptTemplate(BaseModel):
    """Validated, immutable specification of a versioned YAML prompt template."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(..., pattern=r"^[a-z][a-z0-9_]{1,63}$")
    version: str = Field(..., pattern=r"^v[0-9]+(?:\.[0-9]+)?$")
    description: str = Field(..., min_length=5, max_length=600)
    model_tier: ModelTier
    max_output_tokens: int = Field(..., ge=64, le=8192)
    required_variables: list[str] = Field(default_factory=list)
    system_instruction: str = Field(..., min_length=10)
    user_template: str = Field(..., min_length=5)

    @property
    def prompt_id(self) -> str:
        """Return canonical traceable identifier (e.g. `mobility_agent@v1`) (`RNF-04`)."""
        return f"{self.name}@{self.version}"

    @model_validator(mode="after")
    def _validate_template_placeholders(self) -> PromptTemplate:
        found_vars = set(_PLACEHOLDER_RE.findall(self.user_template)) | set(
            _PLACEHOLDER_RE.findall(self.system_instruction)
        )
        declared_vars = set(self.required_variables)
        missing_in_template = declared_vars - found_vars
        undeclared_in_template = found_vars - declared_vars
        if missing_in_template:
            missing_list = ", ".join(sorted(missing_in_template))
            raise ValueError(f"Declared required_variables not used in template: {missing_list}")
        if undeclared_in_template:
            undeclared_list = ", ".join(sorted(undeclared_in_template))
            raise ValueError(f"Template uses undeclared placeholder variables: {undeclared_list}")
        return self

    def render_user_prompt(self, **variables: str) -> str:
        """Substitute `{{var}}` placeholders safely without re-evaluating braces inside values."""
        missing = [var for var in self.required_variables if var not in variables]
        if missing:
            missing_csv = ", ".join(missing)
            raise PromptRegistryError(
                f"Missing required variables for prompt '{self.prompt_id}': {missing_csv}"
            )

        extra = [key for key in variables if key not in self.required_variables]
        if extra:
            extra_csv = ", ".join(sorted(extra))
            raise PromptRegistryError(
                f"Unexpected variables passed to prompt '{self.prompt_id}': {extra_csv}"
            )

        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            return str(variables[var_name])

        return _PLACEHOLDER_RE.sub(_replace, self.user_template).strip()

    def render_system_instruction(self, **variables: str) -> str:
        """Render system instruction (substituting any declared variables if used there)."""
        if not _PLACEHOLDER_RE.search(self.system_instruction):
            return self.system_instruction.strip()

        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            if var_name not in variables:
                raise PromptRegistryError(
                    f"Missing system variable '{var_name}' for prompt '{self.prompt_id}'."
                )
            return str(variables[var_name])

        return _PLACEHOLDER_RE.sub(_replace, self.system_instruction).strip()


class PromptRegistry:
    """Loads, validates, and caches YAML prompt templates from an isolated directory."""

    def __init__(self, prompts_dir: str | Path | None = None) -> None:
        base = Path(prompts_dir) if prompts_dir is not None else _default_prompts_root()
        self._root = base.resolve()
        self._cache: dict[tuple[str, str], PromptTemplate] = {}

    @property
    def root_dir(self) -> Path:
        """Return resolved filesystem root for prompt YAML templates."""
        return self._root

    def get(self, name: str, *, version: str = "v1") -> PromptTemplate:
        """Load and validate `<root>/<name>/<version>.yaml` preventing path traversal."""
        if not _SAFE_IDENTIFIER_RE.fullmatch(name):
            raise PromptRegistryError(f"Invalid prompt identifier '{name}'.")
        if not _SAFE_VERSION_RE.fullmatch(version):
            raise PromptRegistryError(f"Invalid prompt version '{version}'.")

        cache_key = (name, version)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        target_file = (self._root / name / f"{version}.yaml").resolve()
        if not target_file.is_relative_to(self._root) or not target_file.is_file():
            raise PromptRegistryError(
                f"Prompt template '{name}@{version}' was not found under registry root."
            )

        try:
            raw_content = target_file.read_text(encoding="utf-8")
            parsed: Any = yaml.safe_load(raw_content)
        except (OSError, yaml.YAMLError) as exc:
            raise PromptRegistryError(
                f"Failed to parse YAML for prompt '{name}@{version}'."
            ) from exc

        if not isinstance(parsed, dict):
            raise PromptRegistryError(
                f"Prompt file '{name}@{version}' must contain a top-level YAML mapping."
            )

        try:
            template = PromptTemplate.model_validate(parsed)
        except ValidationError as exc:
            raise PromptRegistryError(
                f"Schema validation failed for prompt '{name}@{version}': {exc}"
            ) from exc

        if template.name != name or template.version != version:
            raise PromptRegistryError(
                f"Prompt metadata mismatch: expected '{name}@{version}', "
                f"got '{template.name}@{template.version}'."
            )

        self._cache[cache_key] = template
        return template

    def list_available(self) -> list[str]:
        """List all `<name>@<version>` templates discoverable under `root_dir`."""
        if not self._root.is_dir():
            return []
        discovered: list[str] = []
        for prompt_dir in sorted(self._root.iterdir()):
            if not prompt_dir.is_dir() or not _SAFE_IDENTIFIER_RE.fullmatch(prompt_dir.name):
                continue
            for yaml_file in sorted(prompt_dir.glob("*.yaml")):
                ver = yaml_file.stem
                if _SAFE_VERSION_RE.fullmatch(ver):
                    discovered.append(f"{prompt_dir.name}@{ver}")
        return discovered


@lru_cache(maxsize=1)
def get_default_prompt_registry() -> PromptRegistry:
    """Return process-wide cached `PromptRegistry` bound to `<repo_root>/prompts`."""
    return PromptRegistry()
