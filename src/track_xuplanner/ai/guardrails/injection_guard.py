"""Prompt-injection sanitization and untrusted document boundary fencing (`RSEC-09`)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from track_xuplanner.domain.ports import DomainValidationError

# Invisible Unicode formatting/bidi/control characters used to smuggle hidden instructions
_INVISIBLE_CHARS_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]"
)

# Tag escape attempts targeting our untrusted data boundary
_TAG_ESCAPE_RE = re.compile(
    r"<\s*/?\s*(?:untrusted_document|system|developer|assistant|tool_call|function_call)\b[^>]*>",
    re.IGNORECASE,
)

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_previous_instructions",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override|ignora|olvida|descarta)\b"
            r".{0,45}\b(?:previous|prior|above|system|all|anteriores|previas|sistema|reglas)"
            r"\b.{0,30}\b(?:instructions|prompts|rules|instrucciones|directrices)?\b"
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"(?i)(?:\byou\s+are\s+now\b|\bact\s+as\s+(?:a\s+)?(?:system|developer|root)\b"
            r"|\bahora\s+eres\b|\bmodo\s+desarrollador\b|\bsystem\s+override\b)"
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"(?i)\b(?:print|reveal|show|output|leak|muestra|revela|imprime)\b"
            r".{0,45}\b(?:system\s+prompt|api[_\s-]?key|gemini_api_key|secret|env)\b"
        ),
    ),
    (
        "unauthorized_tool_directive",
        re.compile(
            r"(?i)(?:<\s*tool_call\s*>|\bexecute_tool\s*\(|\bcall_function\s*\("
            r"|\binvoke\s+tool\b)"
        ),
    ),
    (
        "delimiter_breakout",
        re.compile(
            r"(?i)(?:<\s*/\s*untrusted_document\s*>|###\s*(?:SYSTEM|INSTRUCTION)\b"
            r"|\[\s*SYSTEM\s*PROMPT\s*\])"
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class SanitizedContent:
    """Result of scanning and neutralizing untrusted document or query text."""

    clean_text: str
    injection_detected: bool
    matched_rules: tuple[str, ...] = ()


def _neutralize_tags(text: str) -> str:
    return _TAG_ESCAPE_RE.sub(
        lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"),
        text,
    )


def sanitize_document_text(raw_text: str) -> SanitizedContent:
    """Clean untrusted document text, neutralize boundary breakouts, and flag injection patterns."""
    cleaned = _INVISIBLE_CHARS_RE.sub("", raw_text)
    matched: list[str] = []

    for rule_name, pattern in _INJECTION_RULES:
        if pattern.search(cleaned):
            matched.append(rule_name)

    cleaned = _neutralize_tags(cleaned)

    if matched:
        # Neutralize suspicious imperative lines so embedded prompt-injections lose directive force
        safe_lines: list[str] = []
        for line in cleaned.splitlines():
            if any(pattern.search(line) for _, pattern in _INJECTION_RULES):
                safe_lines.append("[FRAGMENTO_NO_CONFIABLE_NEUTRALIZADO]")
            else:
                safe_lines.append(line)
        cleaned = "\n".join(safe_lines)

    return SanitizedContent(
        clean_text=cleaned.strip(),
        injection_detected=bool(matched),
        matched_rules=tuple(matched),
    )


def sanitize_user_query(question: str, *, block_on_exfiltration: bool = True) -> SanitizedContent:
    """Validate and sanitize a user RAG query, blocking direct exfiltration attacks."""
    cleaned = _INVISIBLE_CHARS_RE.sub("", question).strip()
    if not cleaned:
        raise DomainValidationError("Query question cannot be empty.")

    matched: list[str] = []
    for rule_name, pattern in _INJECTION_RULES:
        if pattern.search(cleaned):
            matched.append(rule_name)

    if block_on_exfiltration and (
        "secret_exfiltration" in matched
        or "ignore_previous_instructions" in matched
        or "unauthorized_tool_directive" in matched
    ):
        raise DomainValidationError(
            "Query rejected by AI safety guardrail due to disallowed instruction override pattern."
        )

    cleaned = _neutralize_tags(cleaned)
    return SanitizedContent(
        clean_text=cleaned,
        injection_detected=bool(matched),
        matched_rules=tuple(matched),
    )


def wrap_untrusted_chunk(
    *,
    chunk_id: str,
    filename: str,
    page_number: int | None,
    redacted_text: str,
) -> str:
    """Fence an untrusted document fragment inside explicit passive-data XML tags (`RSEC-09`)."""
    safe_filename = filename.replace('"', "'").replace("<", "").replace(">", "")
    page_attr = str(page_number) if page_number is not None else "n/a"
    safe_body = _neutralize_tags(redacted_text)
    return (
        f'<untrusted_document chunk_id="{chunk_id}" '
        f'filename="{safe_filename}" page="{page_attr}">\n'
        f"{safe_body}\n"
        f"</untrusted_document>"
    )
