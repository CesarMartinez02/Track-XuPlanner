"""Reversible in-memory PII redaction before text reaches external LLM APIs (`RSEC-05`)."""

from __future__ import annotations

import re
from collections.abc import Sequence

PIIEntityKind = str

_EXISTING_PLACEHOLDER_RE = re.compile(r"\[(?:EMAIL|PHONE|ADDRESS|BOOKING_CODE|ID_DOC)_\d+\]")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}(?!\w)"
)
_SPANISH_ADDRESS_RE = re.compile(
    r"\b(?:Calle|Carrera|Cra\.?|Avenida|Av\.?|Paseo|Plaza|Diagonal|Transversal)"
    r"\s+[A-Za-zÁÉÍÓÚÑáéíóúñ0-9.\-]+"
    r"(?:\s+(?:#|No\.?|N[úu]m\.?|km)?\s*[0-9A-Za-z\-]+){1,4}"
    r"(?:,\s*(?:Apto\.?|Apartamento|Piso|Int\.?|Oficina|Local)\s*[0-9A-Za-z\-]+)?",
    re.IGNORECASE,
)
_ENGLISH_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Z][A-Za-z0-9.\-]*(?:\s+[A-Z][A-Za-z0-9.\-]*){0,3}\s+"
    r"(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|Lane|Ln\.?|Drive|Dr\.?)\b"
)
_HYPHEN_BOOKING_RE = re.compile(r"\b(?:RES|BK|TKT|PNR|LOC)-[A-Z0-9]{4,12}\b", re.IGNORECASE)
_CONTEXT_BOOKING_RE = re.compile(
    r"(?i)(\b(?:PNR|localizador|reserva|booking(?:\s*(?:code|ref|id))?|"
    r"c[óo]digo(?:\s+de\s+reserva)?|confirmaci[óo]n|ticket(?:\s*id)?)"
    r"\s*[:#\-]\s*)([A-Z0-9]{5,12})\b"
)
_SPANISH_DNI_NIE_RE = re.compile(r"\b(?:\d{8}[A-HJ-NP-TV-Z]|[XYZ]\d{7}[A-HJ-NP-TV-Z])\b")
_CONTEXT_ID_DOC_RE = re.compile(
    r"(?i)(\b(?:DNI|NIE|NIF|pasaporte|passport|c[ée]dula|CC)\s*[:#\-]\s*)([A-Z0-9\-]{6,14})\b"
)


def _looks_like_booking_token(candidate: str) -> bool:
    """Reject common prose words so only true alphanumeric/uppercase codes are masked."""
    if len(candidate) < 5:
        return False
    has_digit = any(ch.isdigit() for ch in candidate)
    is_all_upper = candidate.isupper() and candidate.isalpha() and len(candidate) <= 8
    return has_digit or is_all_upper


class PIIRedactionSession:
    """Request-scoped reversible mapping between PII values and placeholders (`[EMAIL_1]`)."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        known_addresses: Sequence[str] = (),
    ) -> None:
        self._enabled = enabled
        self._counters: dict[str, int] = {}
        self._key_to_placeholder: dict[tuple[str, str], str] = {}
        self._placeholder_to_raw: dict[str, str] = {}
        self._known_addresses: list[str] = sorted(
            {addr.strip() for addr in known_addresses if addr and len(addr.strip()) >= 5},
            key=len,
            reverse=True,
        )

    def __repr__(self) -> str:
        return (
            f"PIIRedactionSession(enabled={self._enabled}, "
            f"entities={len(self._placeholder_to_raw)})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    @property
    def redacted_count(self) -> int:
        """Return total distinct PII entities masked in this session."""
        return len(self._placeholder_to_raw)

    def _assign_placeholder(self, kind: str, raw_value: str) -> str:
        cleaned = raw_value.strip()
        canonical = " ".join(cleaned.split()).casefold()
        lookup_key = (kind, canonical)
        existing = self._key_to_placeholder.get(lookup_key)
        if existing is not None:
            return existing

        next_idx = self._counters.get(kind, 0) + 1
        self._counters[kind] = next_idx
        placeholder = f"[{kind}_{next_idx}]"
        self._key_to_placeholder[lookup_key] = placeholder
        self._placeholder_to_raw[placeholder] = cleaned
        return placeholder

    def redact(self, text: str) -> str:
        """Mask emails, phones, street addresses, booking codes, and IDs with placeholders."""
        if not self._enabled or not text:
            return text

        working = text

        # 1. Exact user-saved private addresses (from SavedLocation.address_private)
        for addr in self._known_addresses:
            pattern = re.compile(re.escape(addr), re.IGNORECASE)
            if pattern.search(working):
                placeholder = self._assign_placeholder("ADDRESS", addr)
                working = pattern.sub(placeholder, working)

        # 2. Emails
        working = _EMAIL_RE.sub(
            lambda m: self._assign_placeholder("EMAIL", m.group(0)),
            working,
        )

        # 3. Hyphenated & contextual booking codes (before phone/ID regexes)
        working = _HYPHEN_BOOKING_RE.sub(
            lambda m: self._assign_placeholder("BOOKING_CODE", m.group(0)),
            working,
        )

        def _replace_context_booking(match: re.Match[str]) -> str:
            prefix, token = match.group(1), match.group(2)
            if _EXISTING_PLACEHOLDER_RE.fullmatch(token) or not _looks_like_booking_token(token):
                return match.group(0)
            return f"{prefix}{self._assign_placeholder('BOOKING_CODE', token)}"

        working = _CONTEXT_BOOKING_RE.sub(_replace_context_booking, working)

        # 4. National IDs / Passports
        def _replace_context_id(match: re.Match[str]) -> str:
            prefix, token = match.group(1), match.group(2)
            if not any(ch.isdigit() for ch in token):
                return match.group(0)
            return f"{prefix}{self._assign_placeholder('ID_DOC', token)}"

        working = _CONTEXT_ID_DOC_RE.sub(_replace_context_id, working)
        working = _SPANISH_DNI_NIE_RE.sub(
            lambda m: self._assign_placeholder("ID_DOC", m.group(0)),
            working,
        )

        # 5. Street addresses (Spanish & English patterns)
        working = _SPANISH_ADDRESS_RE.sub(
            lambda m: self._assign_placeholder("ADDRESS", m.group(0)),
            working,
        )
        working = _ENGLISH_ADDRESS_RE.sub(
            lambda m: self._assign_placeholder("ADDRESS", m.group(0)),
            working,
        )

        # 6. Phone numbers
        working = _PHONE_RE.sub(
            lambda m: self._assign_placeholder("PHONE", m.group(0)),
            working,
        )

        return working

    def restore(self, text: str) -> str:
        """Restore placeholders in an LLM response back to original local values."""
        if not self._enabled or not text or not self._placeholder_to_raw:
            return text

        def _rehydrate(match: re.Match[str]) -> str:
            token = match.group(0)
            return self._placeholder_to_raw.get(token, token)

        return _EXISTING_PLACEHOLDER_RE.sub(_rehydrate, text)
