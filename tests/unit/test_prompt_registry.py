"""Unit tests for versioned YAML `PromptRegistry` (`ai/prompt_registry.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from track_xuplanner.ai.prompt_registry import (
    PromptRegistry,
    PromptRegistryError,
    get_default_prompt_registry,
)


def test_default_registry_loads_all_v1_prompts_and_renders_safely() -> None:
    registry = get_default_prompt_registry()
    available = registry.list_available()

    assert "ticket_extractor@v1" in available
    assert "rag_qa@v1" in available
    assert "mobility_agent@v1" in available

    extractor = registry.get("ticket_extractor", version="v1")
    assert extractor.prompt_id == "ticket_extractor@v1"
    assert extractor.model_tier == "light"
    rendered_ext = extractor.render_user_prompt(
        fenced_document='<untrusted_document>{"literal_json_braces": true}</untrusted_document>'
    )
    assert '{"literal_json_braces": true}' in rendered_ext

    rag = registry.get("rag_qa", version="v1")
    assert rag.prompt_id == "rag_qa@v1"
    # Second fetch hits cache
    assert registry.get("rag_qa", version="v1") is rag
    rendered_rag = rag.render_user_prompt(
        fenced_chunks="<untrusted_document>Chunk 1</untrusted_document>",
        redacted_question="¿Qué dice de [BOOKING_CODE_1]?",
    )
    assert "[BOOKING_CODE_1]" in rendered_rag
    assert "no consta en tus documentos" in rag.render_system_instruction()

    agent = registry.get("mobility_agent", version="v1")
    assert agent.prompt_id == "mobility_agent@v1"
    assert agent.model_tier == "agent"
    rendered_agent = agent.render_user_prompt(
        current_time_iso="2026-12-28T12:00:00Z",
        request_mode="disruption",
        disruption_context="Lluvia intensa reportada",
        user_request="¿A qué hora salgo hacia Oficina?",
    )
    assert "Lluvia intensa reportada" in rendered_agent
    assert "Oficina" in rendered_agent


def test_prompt_rendering_rejects_missing_or_unexpected_variables() -> None:
    registry = get_default_prompt_registry()
    rag = registry.get("rag_qa", version="v1")

    with pytest.raises(PromptRegistryError, match="Missing required variables"):
        rag.render_user_prompt(fenced_chunks="solo un argumento")

    with pytest.raises(PromptRegistryError, match="Unexpected variables"):
        rag.render_user_prompt(
            fenced_chunks="ok",
            redacted_question="ok",
            injected_extra="no permitido",
        )


def test_prompt_registry_blocks_traversal_and_invalid_yaml_schemas(tmp_path: Path) -> None:
    custom_root = tmp_path / "prompts"
    bad_dir = custom_root / "broken_prompt"
    bad_dir.mkdir(parents=True)

    # Undeclared placeholder variable in user_template
    (bad_dir / "v1.yaml").write_text(
        "name: broken_prompt\n"
        "version: v1\n"
        "description: Broken template with undeclared placeholder.\n"
        "model_tier: light\n"
        "max_output_tokens: 200\n"
        "required_variables: []\n"
        "system_instruction: Valid system instruction text.\n"
        "user_template: Hello {{undeclared_var}}\n",
        encoding="utf-8",
    )

    # Mismatched name inside file
    (bad_dir / "v2.yaml").write_text(
        "name: other_name\n"
        "version: v2\n"
        "description: Name mismatch test template.\n"
        "model_tier: light\n"
        "max_output_tokens: 200\n"
        "required_variables: []\n"
        "system_instruction: Valid system instruction text.\n"
        "user_template: Static user prompt.\n",
        encoding="utf-8",
    )

    registry = PromptRegistry(custom_root)

    with pytest.raises(PromptRegistryError):
        registry.get("../etc/passwd", version="v1")

    with pytest.raises(PromptRegistryError):
        registry.get("broken_prompt", version="../../secret")

    with pytest.raises(PromptRegistryError):
        registry.get("nonexistent_prompt", version="v1")

    with pytest.raises(PromptRegistryError, match="Schema validation failed"):
        registry.get("broken_prompt", version="v1")

    with pytest.raises(PromptRegistryError, match="metadata mismatch"):
        registry.get("broken_prompt", version="v2")
