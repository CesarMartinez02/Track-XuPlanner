"""End-to-end integration tests for `/api/v1/documents` (hybrid + keyless fallback + citations)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from httpx import ASGITransport, AsyncClient

from tests.conftest import make_settings
from tests.unit.test_rag_hybrid_and_fallback import build_synthetic_pdf
from track_xuplanner.api.deps import get_optional_llm_client
from track_xuplanner.domain.models import (
    DEGRADED_RAG_WARNING,
    NO_DOCUMENT_EVIDENCE_RESPONSE,
)
from track_xuplanner.domain.ports import (
    EmbeddingResult,
    LLMGenerationResult,
    ModelTier,
    TokenUsage,
)
from track_xuplanner.main import create_app


class _FakeRagLLMClient:
    """Deterministic mock `LLMClient` for hybrid ingestion, backfill, and grounded synthesis."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.embedded_batches: list[list[str]] = []

    async def generate_text(
        self,
        prompt: str | list[dict[str, Any]],
        *,
        tier: ModelTier = "agent",
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMGenerationResult:
        prompt_str = str(prompt)
        self.prompts.append(prompt_str)
        _ = (system_instruction, max_output_tokens)

        if tier == "light":
            payload = {
                "reservation_kind": "hotel",
                "provider_name": "Hotel Central",
                "event_date_iso": "2026-12-30",
                "location_label": "Madrid",
                "cancellation_policy": "Cancelación gratuita hasta 48h antes.",
                "check_in_or_tolerance": "Check-in 15:00, tolerancia hasta 23:30.",
            }
            return LLMGenerationResult(
                text=json.dumps(payload),
                model="gemini-3.5-flash-lite",
                latency_ms=12.0,
                stored=False,
                usage=TokenUsage(total_tokens=40),
            )

        # Extract first chunk_id from <untrusted_document chunk_id="...">
        chunk_id = ""
        marker = 'chunk_id="'
        if marker in prompt_str:
            start = prompt_str.index(marker) + len(marker)
            chunk_id = prompt_str[start : prompt_str.index('"', start)]

        answer_json = {
            "found": True,
            "answer": (
                "Puedes cancelar sin penalización hasta 48 horas antes [Fuente: reserva_hotel.pdf]."
            ),
            "cited_chunk_ids": [chunk_id] if chunk_id else [],
        }
        return LLMGenerationResult(
            text=json.dumps(answer_json),
            model="gemini-4-hydrogen",
            latency_ms=25.0,
            stored=False,
            usage=TokenUsage(total_tokens=95),
        )

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        output_dimensionality: int | None = None,
    ) -> EmbeddingResult:
        _ = output_dimensionality
        batch = list(texts)
        self.embedded_batches.append(batch)
        vectors: list[list[float]] = []
        for txt in batch:
            low = txt.casefold()
            if "cancel" in low or "hotel" in low:
                vectors.append([0.92, 0.08, 0.0])
            elif "museo" in low or "entrada" in low:
                vectors.append([0.08, 0.92, 0.0])
            else:
                vectors.append([0.1, 0.1, 0.8])
        return EmbeddingResult(
            embeddings=vectors,
            model="gemini-embedding-001",
            latency_ms=8.0,
        )


async def test_keyless_fallback_upload_query_and_lazy_hybrid_upgrade(tmp_path: Path) -> None:
    db_file = tmp_path / "vault.db"
    vec_dir = tmp_path / "vector_store"
    up_dir = tmp_path / "uploads"

    settings = make_settings(
        app_env="test",
        gemini_api_key=None,
        database_url=f"sqlite:///{db_file.as_posix()}",
        vector_store_dir=vec_dir.as_posix(),
        upload_dir=up_dir.as_posix(),
    )
    app = create_app(settings=settings)

    pdf_bytes = build_synthetic_pdf(
        [
            "Hotel Central\nUbicacion: Madrid\nFecha: 2026-12-30\n"
            "Politica: Cancelacion gratuita hasta 48 horas antes de la fecha de llegada."
        ]
    )
    txt_bytes = (
        "Entrada Museo Nacional — Fecha: 2026-12-31.\n"
        "Acceso permitido con 15 minutos de tolerancia máxima sobre la hora impresa."
    ).encode()

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 1. Keyless PDF + TXT upload (`indexing_mode == "lexical-fallback"`)
            up_pdf = await client.post(
                "/api/v1/documents",
                files={"file": ("reserva_hotel.pdf", pdf_bytes, "application/pdf")},
            )
            assert up_pdf.status_code == 201
            pdf_doc = up_pdf.json()
            pdf_id = pdf_doc["id"]
            assert pdf_doc["indexing_mode"] == "lexical-fallback"
            assert pdf_doc["metadata"]["reservation_kind"] == "hotel"
            assert pdf_doc["metadata"]["event_date_iso"] == "2026-12-30"

            up_txt = await client.post(
                "/api/v1/documents",
                files={"file": ("entrada_museo.txt", txt_bytes, "text/plain")},
            )
            assert up_txt.status_code == 201
            txt_id = up_txt.json()["id"]

            listed = await client.get("/api/v1/documents")
            assert listed.status_code == 200
            assert len(listed.json()) == 2

            # 2. Keyless RAG query -> extractive answer with citations + degraded warning
            q_hotel = await client.post(
                "/api/v1/documents/query",
                json={"question": "¿Cuál es la política de cancelación del hotel?"},
            )
            assert q_hotel.status_code == 200
            ans_hotel = q_hotel.json()
            assert ans_hotel["found_in_documents"] is True
            assert ans_hotel["degraded"] is True
            assert ans_hotel["warning"] == DEGRADED_RAG_WARNING
            assert len(ans_hotel["citations"]) >= 1
            assert ans_hotel["citations"][0]["filename"] == "reserva_hotel.pdf"
            assert ans_hotel["citations"][0]["page_number"] == 1

            # 3. Unrelated question -> strict "no consta en tus documentos" (`RF-06`)
            q_missing = await client.post(
                "/api/v1/documents/query",
                json={"question": "¿Qué incluye el crucero espacial a Júpiter?"},
            )
            assert q_missing.status_code == 200
            ans_missing = q_missing.json()
            assert ans_missing["found_in_documents"] is False
            assert ans_missing["answer"] == NO_DOCUMENT_EVIDENCE_RESPONSE
            assert ans_missing["citations"] == []

            # 4. Activate Gemini LLM client -> lazy backfill upgrades documents to "hybrid"!
            fake_llm = _FakeRagLLMClient()
            app.dependency_overrides[get_optional_llm_client] = lambda: fake_llm

            q_hybrid = await client.post(
                "/api/v1/documents/query",
                json={"question": "¿Hasta cuándo puedo cancelar el hotel sin penalización?"},
            )
            assert q_hybrid.status_code == 200
            ans_hybrid = q_hybrid.json()
            assert ans_hybrid["found_in_documents"] is True
            assert ans_hybrid["degraded"] is False
            assert ans_hybrid["indexing_mode"] == "hybrid"
            assert ans_hybrid["warning"] is None
            assert len(ans_hybrid["citations"]) == 1
            assert ans_hybrid["citations"][0]["document_id"] == pdf_id

            upgraded_doc = await client.get(f"/api/v1/documents/{pdf_id}")
            assert upgraded_doc.status_code == 200
            assert upgraded_doc.json()["indexing_mode"] == "hybrid"

            # 5. Delete documents and verify disk + DB cleanup
            del_pdf = await client.delete(f"/api/v1/documents/{pdf_id}")
            assert del_pdf.status_code == 204
            assert (await client.get(f"/api/v1/documents/{pdf_id}")).status_code == 404

            del_txt = await client.delete(f"/api/v1/documents/{txt_id}")
            assert del_txt.status_code == 204
            assert list(up_dir.iterdir()) == []
    finally:
        await app.state.db_manager.dispose()
