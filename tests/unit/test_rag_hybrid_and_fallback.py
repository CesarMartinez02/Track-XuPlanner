"""Unit tests for `SqliteHybridVectorStore`, PDF extraction, and BM25/RRF ranking."""

from __future__ import annotations

import io
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import ArrayObject, DecodedStreamObject, DictionaryObject, NameObject

from track_xuplanner.adapters.vector_store.sqlite_hybrid_store import (
    SqliteHybridVectorStore,
    tokenize_for_bm25,
)
from track_xuplanner.ai.rag.ingestion import (
    chunk_text_segments,
    extract_metadata_heuristically,
    extract_pages_from_bytes,
)
from track_xuplanner.domain.models import DocumentChunk


def build_synthetic_pdf(pages_text: list[str]) -> bytes:
    """Create a valid in-memory multi-page PDF with extractable Latin-1/ASCII text via `pypdf`."""
    writer = PdfWriter()
    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        resources = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_dict})}
        )
        page[NameObject("/Resources")] = resources

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        ops = ["BT", "/F1 11 Tf", "40 740 Td", "16 TL"]
        for line in lines:
            escaped = (
                line.encode("latin-1", errors="replace")
                .decode("latin-1")
                .replace("\\", "\\\\")
                .replace("(", "\\(")
                .replace(")", "\\)")
            )
            ops.append(f"({escaped}) Tj T*")
        ops.append("ET")

        stream = DecodedStreamObject()
        stream.set_data("\n".join(ops).encode("latin-1"))
        page[NameObject("/Contents")] = ArrayObject([writer._add_object(stream)])

    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_extraction_chunking_and_heuristic_metadata() -> None:
    pdf_bytes = build_synthetic_pdf(
        [
            "Hotel Mirador\nUbicacion: Madrid Centro\nFecha: 2026-12-30\n"
            "Cancelacion gratuita hasta 24 horas antes del arribo.",
            "Check-in desde las 15:00 con tolerancia maxima hasta las 23:00. "
            + ("Detalle. " * 110),
        ]
    )
    pages = extract_pages_from_bytes(pdf_bytes, document_type="pdf")
    assert len(pages) == 2
    assert pages[0][0] == 1
    assert pages[1][0] == 2

    chunks = chunk_text_segments(pages, chunk_size=350, chunk_overlap=60)
    assert len(chunks) >= 3
    assert chunks[0][0] == 1

    meta = extract_metadata_heuristically(pages[0][1] + "\n" + pages[1][1], "hotel_mirador.pdf")
    assert meta.reservation_kind == "hotel"
    assert meta.event_date_iso == "2026-12-30"
    assert meta.location_label == "Madrid Centro"
    assert meta.cancellation_policy is not None
    assert meta.check_in_or_tolerance is not None


async def test_sqlite_hybrid_store_bm25_rrf_backfill_and_deletion(tmp_path: Path) -> None:
    store = SqliteHybridVectorStore(tmp_path / "vec_store")
    chunks = [
        DocumentChunk(
            id="d1:0",
            document_id="d1",
            filename="vuelo_iberia.pdf",
            chunk_index=0,
            page_number=1,
            text="El embarque cierra 20 minutos antes de la salida del vuelo.",
            redacted_text="El embarque cierra 20 minutos antes de la salida del vuelo.",
        ),
        DocumentChunk(
            id="d2:0",
            document_id="d2",
            filename="restaurante_luna.txt",
            chunk_index=0,
            page_number=None,
            text="Tolerancia de reserva en mesa de 15 minutos; cancelación sin cargo 4h antes.",
            redacted_text=(
                "Tolerancia de reserva en mesa de 15 minutos; cancelación sin cargo 4h antes."
            ),
        ),
    ]

    # 1. Insert without embeddings (lexical fallback mode)
    await store.upsert_chunks(chunks, embeddings=None)
    pending = await store.list_chunks_without_embeddings()
    assert len(pending) == 2

    lex_hits = await store.search("¿Cuándo cierra el embarque del vuelo?", query_embedding=None)
    assert len(lex_hits) >= 1
    assert lex_hits[0].chunk.id == "d1:0"

    unrelated = await store.search("alquiler de submarino nuclear", query_embedding=None)
    assert unrelated == []

    # 2. Lazy backfill embeddings and run hybrid RRF search
    upgraded = await store.backfill_embeddings(
        {
            "d1:0": [0.95, 0.05, 0.0],
            "d2:0": [0.05, 0.95, 0.0],
        }
    )
    assert upgraded == {"d1", "d2"}
    assert await store.list_chunks_without_embeddings() == []

    hybrid_hits = await store.search(
        "política si cancelo la cena",
        query_embedding=[0.02, 0.98, 0.0],
        top_k=2,
    )
    assert hybrid_hits[0].chunk.id == "d2:0"
    assert hybrid_hits[0].semantic_score > 0.9

    # 3. Delete document d1 and verify removal
    await store.delete_by_document_id("d1")
    remaining = await store.search("embarque vuelo", query_embedding=[0.99, 0.01, 0.0])
    assert all(item.chunk.document_id != "d1" for item in remaining)


def test_tokenize_for_bm25_normalizes_accents_and_plurals() -> None:
    t1 = tokenize_for_bm25("Cancelaciones y pólizas")
    t2 = tokenize_for_bm25("cancelacion poliza")
    assert t1 == t2
