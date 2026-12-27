"""Unit tests for reversible PII redaction (`ai/guardrails/pii_redactor.py`)."""

from __future__ import annotations

from track_xuplanner.ai.guardrails.pii_redactor import PIIRedactionSession


def test_pii_redactor_masks_and_restores_all_supported_entity_types() -> None:
    session = PIIRedactionSession(
        enabled=True,
        known_addresses=["Carrera 11 # 82-71, Apto 401"],
    )
    original = (
        "Reserva confirmada para ana.viajera@dominio.com, tel +34 611-222-333. "
        "Código de reserva: XK92PL7 y ticket RES-908172. "
        "Pasaporte: AB9988776, DNI 12345678Z. "
        "Recogida en Carrera 11 # 82-71, Apto 401 y llegada a Calle Mayor 45, Piso 2. "
        "Contacto copia: ana.viajera@dominio.com y PNR: XK92PL7."
    )

    redacted = session.redact(original)

    assert "ana.viajera@dominio.com" not in redacted
    assert "611-222-333" not in redacted
    assert "XK92PL7" not in redacted
    assert "RES-908172" not in redacted
    assert "AB9988776" not in redacted
    assert "12345678Z" not in redacted
    assert "Carrera 11" not in redacted
    assert "Calle Mayor 45" not in redacted

    # Consistent placeholder reuse for repeated email and PNR
    assert redacted.count("[EMAIL_1]") == 2
    assert redacted.count("[BOOKING_CODE_2]") == 2
    assert "[PHONE_1]" in redacted
    assert "[ADDRESS_1]" in redacted
    assert "[ADDRESS_2]" in redacted
    assert "[ID_DOC_1]" in redacted

    # Safe repr never dumps mapping
    assert "ana.viajera" not in repr(session)
    assert "XK92PL7" not in str(session)

    # Exact round-trip restoration on LLM answer referencing placeholders
    llm_reply = "Tu reserva [BOOKING_CODE_2] asociada a [EMAIL_1] tiene recogida en [ADDRESS_1]."
    restored = session.restore(llm_reply)
    assert "XK92PL7" in restored
    assert "ana.viajera@dominio.com" in restored
    assert "Carrera 11 # 82-71, Apto 401" in restored


def test_pii_redactor_disabled_mode_is_noop() -> None:
    session = PIIRedactionSession(enabled=False)
    sample = "Correo directo user@example.com"
    assert session.redact(sample) == sample
    assert session.restore(sample) == sample
    assert session.redacted_count == 0
