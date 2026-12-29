"""Secure PDF/text ingestion, chunking, and metadata extraction (`RF-04`, `RF-05`, `RSEC-08`)."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from track_xuplanner.ai.guardrails.injection_guard import (
    sanitize_document_text,
    wrap_untrusted_chunk,
)
from track_xuplanner.ai.guardrails.pii_redactor import PIIRedactionSession
from track_xuplanner.ai.prompt_registry import PromptRegistry, get_default_prompt_registry
from track_xuplanner.core.observability import (
    ObservabilityRegistry,
    get_default_observability_registry,
)
from track_xuplanner.domain.models import (
    DocumentChunk,
    DocumentType,
    ExtractedTicketMetadata,
    IndexingMode,
    ReservationKind,
    VaultDocument,
)
from track_xuplanner.domain.ports import (
    DocumentRepository,
    InvalidUploadError,
    LLMClient,
    LLMProviderError,
    UnsupportedMediaTypeError,
    UploadTooLargeError,
    VectorStore,
)

logger = logging.getLogger(__name__)

_ALLOWED_TEXT_EXTENSIONS = frozenset({".txt", ".md"})
_ALLOWED_EXTENSIONS = frozenset({".pdf", ".txt", ".md"})
_FORBIDDEN_BINARY_SIGNATURES = (
    b"MZ",
    b"\x7fELF",
    b"#!",
    b"PK\x03\x04",
    b"Rar!\x1a\x07",
)
_UNSAFE_PDF_TOKENS = (b"/JavaScript", b"/JS", b"/Launch")
_FILENAME_CLEAN_RE = re.compile(r"[^A-Za-z0-9ÁÉÍÓÚÑáéíóúñ._\- ]+")

_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2})?)\b")
_SLASH_DATE_RE = re.compile(r"\b(\d{2})/(\d{2})/(20\d{2})\b")
_CANCELLATION_KEYWORDS = (
    "cancelaci",
    "cancelar",
    "reembols",
    "cancellation",
    "refund",
    "penalizaci",
    "non-refundable",
)
_TOLERANCE_KEYWORDS = (
    "tolerancia",
    "check-in",
    "check in",
    "embarque",
    "boarding",
    "puerta",
    "presentarse",
    "minutos antes",
    "minutes before",
    "grace period",
    "llegada",
)
_PROVIDER_LABEL_RE = re.compile(
    r"(?im)^\s*(?:proveedor|operador|aerol[íi]nea|hotel|restaurante|evento|empresa|provider|venue)"
    r"\s*[:\-]\s*(.{2,100})$"
)
_LOCATION_LABEL_RE = re.compile(
    r"(?im)^\s*(?:ubicaci[óo]n|lugar|destino|ciudad|terminal|recinto|location|city)"
    r"\s*[:\-]\s*(.{2,100})$"
)
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def sanitize_display_filename(raw_filename: str | None) -> tuple[str, str]:
    """Strip path traversal components and return `(safe_display_name, lower_extension)`."""
    candidate = (raw_filename or "document.txt").replace("\\", "/").strip()
    basename = Path(candidate).name.strip()
    basename = _FILENAME_CLEAN_RE.sub("_", basename).lstrip(".")
    if not basename:
        basename = "document.txt"

    ext = Path(basename).suffix.lower()
    stem = Path(basename).stem[:120].strip() or "document"
    safe_display = f"{stem}{ext}" if ext else stem
    return safe_display, ext


def validate_upload_bytes(
    *,
    raw_filename: str | None,
    content_bytes: bytes,
    max_upload_size_mb: int,
) -> tuple[str, str, DocumentType]:
    """Validate file size, extension, and binary magic bytes (`RSEC-08`)."""
    max_bytes = max_upload_size_mb * 1024 * 1024
    if not content_bytes:
        raise InvalidUploadError("Uploaded file cannot be empty.")
    if len(content_bytes) > max_bytes:
        raise UploadTooLargeError(
            f"Uploaded file exceeds the maximum allowed size of {max_upload_size_mb} MB."
        )

    safe_name, ext = sanitize_display_filename(raw_filename)
    if ext not in _ALLOWED_EXTENSIONS:
        raise UnsupportedMediaTypeError(
            "Unsupported file extension. Only .pdf, .txt, and .md documents are allowed."
        )

    for sig in _FORBIDDEN_BINARY_SIGNATURES:
        if content_bytes.startswith(sig):
            raise UnsupportedMediaTypeError(
                "Binary executables and compressed archives are strictly rejected."
            )

    if ext == ".pdf":
        if not content_bytes.startswith(b"%PDF-"):
            raise UnsupportedMediaTypeError(
                "File header does not match a valid PDF signature (%PDF-)."
            )
        for token in _UNSAFE_PDF_TOKENS:
            if token in content_bytes:
                raise InvalidUploadError(
                    "PDF contains active scripts or launch actions and was rejected for safety."
                )
        return safe_name, ext, "pdf"

    if b"\x00" in content_bytes:
        raise UnsupportedMediaTypeError("Null bytes detected in plain-text document upload.")
    try:
        decoded = content_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidUploadError("Plain-text documents must be valid UTF-8.") from exc

    if not decoded.strip():
        raise InvalidUploadError("Uploaded text document contains only whitespace.")

    return safe_name, ext, "text"


def extract_pages_from_bytes(
    content_bytes: bytes,
    *,
    document_type: DocumentType,
) -> list[tuple[int | None, str]]:
    """Extract `(page_number, text)` pairs from a validated PDF or plain-text payload."""
    if document_type == "text":
        return [(None, content_bytes.decode("utf-8"))]

    try:
        reader = PdfReader(io.BytesIO(content_bytes))
        if reader.is_encrypted:
            raise InvalidUploadError("Encrypted PDF documents cannot be indexed.")
        pages: list[tuple[int | None, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages.append((idx, page_text))
    except InvalidUploadError:
        raise
    except (PdfReadError, ValueError, OSError) as exc:
        raise InvalidUploadError("Malformed PDF structure could not be parsed.") from exc

    if not pages:
        raise InvalidUploadError("PDF contains no extractable text.")
    return pages


def chunk_text_segments(
    pages: Sequence[tuple[int | None, str]],
    *,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[tuple[int | None, str]]:
    """Split page texts into overlapping semantic chunks preserving source `page_number`."""
    safe_size = max(200, chunk_size)
    safe_overlap = max(0, min(chunk_overlap, safe_size // 2))
    chunks: list[tuple[int | None, str]] = []

    for page_num, raw_page in pages:
        normalized = re.sub(r"\n{3,}", "\n\n", raw_page.strip())
        if not normalized:
            continue
        if len(normalized) <= safe_size:
            chunks.append((page_num, normalized))
            continue

        cursor = 0
        text_len = len(normalized)
        while cursor < text_len:
            end = min(text_len, cursor + safe_size)
            if end < text_len:
                # Prefer breaking on paragraph, newline, sentence, or space
                for sep in ("\n\n", "\n", ". ", " "):
                    split_pos = normalized.rfind(sep, cursor + safe_size // 2, end)
                    if split_pos != -1:
                        end = split_pos + len(sep)
                        break
            piece = normalized[cursor:end].strip()
            if piece:
                chunks.append((page_num, piece))
            if end >= text_len:
                break
            cursor = max(cursor + 1, end - safe_overlap)

    return chunks


def extract_metadata_heuristically(text: str, filename: str) -> ExtractedTicketMetadata:
    """Deterministic local metadata extractor used as fallback when no Gemini key is active."""
    lowered = f"{filename}\n{text}".casefold()

    kind: ReservationKind = "other"
    if any(k in lowered for k in ("vuelo", "flight", "aerol", "boarding", "embarque")):
        kind = "flight"
    elif any(k in lowered for k in ("tren", "renfe", "autob", "bus ", "estaci", "train")):
        kind = "train_bus"
    elif any(k in lowered for k in ("hotel", "alojamiento", "habitaci", "estancia", "check-out")):
        kind = "hotel"
    elif any(k in lowered for k in ("restaurante", "comensales", "mesa ", "cena", "dinner")):
        kind = "restaurant"
    elif any(k in lowered for k in ("póliza", "poliza", "seguro", "cobertura", "insurance")):
        kind = "insurance_policy"
    elif any(k in lowered for k in ("entrada", "concierto", "museo", "teatro", "ticket", "acceso")):
        kind = "event_ticket"

    event_date: str | None = None
    iso_match = _ISO_DATE_RE.search(text)
    if iso_match:
        event_date = iso_match.group(1).replace(" ", "T")
    else:
        slash_match = _SLASH_DATE_RE.search(text)
        if slash_match:
            day, month, year = slash_match.groups()
            event_date = f"{year}-{month}-{day}"

    sentences = [s.strip() for s in re.split(r"(?<=[\.\n])\s+", text) if s and len(s.strip()) >= 8]

    cancellation_lines = [
        s for s in sentences if any(kw in s.casefold() for kw in _CANCELLATION_KEYWORDS)
    ]
    tolerance_lines = [
        s for s in sentences if any(kw in s.casefold() for kw in _TOLERANCE_KEYWORDS)
    ]

    provider_match = _PROVIDER_LABEL_RE.search(text)
    location_match = _LOCATION_LABEL_RE.search(text)

    return ExtractedTicketMetadata(
        reservation_kind=kind,
        provider_name=provider_match.group(1).strip()[:160] if provider_match else None,
        event_date_iso=event_date,
        location_label=location_match.group(1).strip()[:160] if location_match else None,
        cancellation_policy=" ".join(cancellation_lines[:2])[:500] if cancellation_lines else None,
        check_in_or_tolerance=" ".join(tolerance_lines[:2])[:500] if tolerance_lines else None,
        extraction_source="heuristic-fallback",
    )


async def _extract_metadata_with_llm(
    *,
    redacted_preview: str,
    filename: str,
    llm_client: LLMClient,
    pii_session: PIIRedactionSession,
    fallback: ExtractedTicketMetadata,
    prompt_registry: PromptRegistry | None = None,
) -> ExtractedTicketMetadata:
    """Use `gemini-3.5-flash-lite` over PII-redacted text via versioned `ticket_extractor@v1`."""
    fenced = wrap_untrusted_chunk(
        chunk_id="preview-0",
        filename=filename,
        page_number=1,
        redacted_text=redacted_preview[:2500],
    )
    registry = prompt_registry or get_default_prompt_registry()
    template = registry.get("ticket_extractor", version="v1")
    user_prompt = template.render_user_prompt(fenced_document=fenced)

    try:
        res = await llm_client.generate_text(
            user_prompt,
            tier=template.model_tier,
            system_instruction=template.render_system_instruction(),
            max_output_tokens=template.max_output_tokens,
        )
        json_match = _JSON_BLOCK_RE.search(res.text)
        if not json_match:
            return fallback
        raw_obj: dict[str, Any] = json.loads(json_match.group(0))
        valid_kinds = {
            "flight",
            "train_bus",
            "hotel",
            "restaurant",
            "event_ticket",
            "insurance_policy",
            "other",
        }
        raw_kind = str(raw_obj.get("reservation_kind") or fallback.reservation_kind)
        kind = cast(
            ReservationKind,
            raw_kind if raw_kind in valid_kinds else fallback.reservation_kind,
        )

        def _clean_field(key: str, max_len: int, fb_val: str | None) -> str | None:
            val = raw_obj.get(key)
            if isinstance(val, str) and val.strip():
                return pii_session.restore(val.strip())[:max_len]
            return fb_val

        return ExtractedTicketMetadata(
            reservation_kind=kind,
            provider_name=_clean_field("provider_name", 160, fallback.provider_name),
            event_date_iso=_clean_field("event_date_iso", 64, fallback.event_date_iso),
            location_label=_clean_field("location_label", 160, fallback.location_label),
            cancellation_policy=_clean_field(
                "cancellation_policy", 500, fallback.cancellation_policy
            ),
            check_in_or_tolerance=_clean_field(
                "check_in_or_tolerance", 500, fallback.check_in_or_tolerance
            ),
            extraction_source="gemini",
        )
    except (LLMProviderError, json.JSONDecodeError, ValueError, KeyError) as exc:
        logger.warning("Falling back to heuristic metadata extractor (%s)", type(exc).__name__)
        return fallback


def _persist_isolated_upload(
    *,
    upload_dir: str | Path,
    document_id: str,
    extension: str,
    content_bytes: bytes,
) -> str:
    """Write validated upload bytes to `<upload_dir>/<uuid><ext>` preventing path traversal."""
    root = Path(upload_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    storage_filename = f"{document_id}{extension}"
    target = (root / storage_filename).resolve()
    if not target.is_relative_to(root):
        raise InvalidUploadError("Invalid upload target path.")
    target.write_bytes(content_bytes)
    return storage_filename


def remove_stored_upload(*, upload_dir: str | Path, storage_filename: str) -> None:
    """Safely delete an isolated upload file if present inside `upload_dir`."""
    root = Path(upload_dir).resolve()
    safe_name = Path(storage_filename).name
    target = (root / safe_name).resolve()
    if target.is_relative_to(root) and target.is_file():
        target.unlink(missing_ok=True)


class DocumentIngestionService:
    """Coordinates secure upload validation, guardrails, metadata extraction, and indexing."""

    def __init__(
        self,
        *,
        document_repo: DocumentRepository,
        vector_store: VectorStore,
        upload_dir: str | Path,
        max_upload_size_mb: int = 5,
        enable_pii_redaction: bool = True,
        known_addresses: Sequence[str] = (),
        llm_client: LLMClient | None = None,
        observability: ObservabilityRegistry | None = None,
    ) -> None:
        self._document_repo = document_repo
        self._vector_store = vector_store
        self._upload_dir = upload_dir
        self._max_upload_size_mb = max_upload_size_mb
        self._enable_pii_redaction = enable_pii_redaction
        self._known_addresses = tuple(known_addresses)
        self._llm_client = llm_client
        self._observability = observability or get_default_observability_registry()

    async def ingest(
        self,
        *,
        raw_filename: str | None,
        content_type: str | None,
        content_bytes: bytes,
    ) -> VaultDocument:
        """Validate, sanitize, extract metadata, embed (or lexical-fallback), and store document."""
        started = time.perf_counter()
        safe_filename, ext, doc_type = validate_upload_bytes(
            raw_filename=raw_filename,
            content_bytes=content_bytes,
            max_upload_size_mb=self._max_upload_size_mb,
        )
        normalized_mime = (
            "application/pdf"
            if doc_type == "pdf"
            else (content_type.split(";")[0].strip() if content_type else "text/plain")
        )
        sha256_hash = hashlib.sha256(content_bytes).hexdigest()

        raw_pages = extract_pages_from_bytes(content_bytes, document_type=doc_type)
        pii_session = PIIRedactionSession(
            enabled=self._enable_pii_redaction,
            known_addresses=self._known_addresses,
        )

        sanitized_pages: list[tuple[int | None, str]] = []
        any_injection = False
        for page_num, page_text in raw_pages:
            scan = sanitize_document_text(page_text)
            if scan.injection_detected:
                any_injection = True
            if scan.clean_text:
                sanitized_pages.append((page_num, scan.clean_text))

        if not sanitized_pages:
            raise InvalidUploadError("Document contained no usable text after sanitization.")

        raw_chunks = chunk_text_segments(sanitized_pages)
        if not raw_chunks:
            raise InvalidUploadError("Document produced zero indexable chunks.")

        doc_id = str(uuid.uuid4())
        chunks: list[DocumentChunk] = []
        for idx, (page_num, chunk_txt) in enumerate(raw_chunks):
            redacted_txt = pii_session.redact(chunk_txt)
            chunks.append(
                DocumentChunk(
                    id=f"{doc_id}:chunk:{idx}",
                    document_id=doc_id,
                    filename=safe_filename,
                    chunk_index=idx,
                    page_number=page_num,
                    text=chunk_txt,
                    redacted_text=redacted_txt,
                )
            )

        combined_local_preview = "\n\n".join(c.text for c in chunks[:3])
        combined_redacted_preview = "\n\n".join(c.redacted_text for c in chunks[:3])

        heuristic_meta = extract_metadata_heuristically(combined_local_preview, safe_filename)
        if self._llm_client is not None:
            metadata = await _extract_metadata_with_llm(
                redacted_preview=combined_redacted_preview,
                filename=safe_filename,
                llm_client=self._llm_client,
                pii_session=pii_session,
                fallback=heuristic_meta,
            )
        else:
            metadata = heuristic_meta

        indexing_mode: IndexingMode = "lexical-fallback"
        embeddings: list[list[float]] | None = None
        if self._llm_client is not None:
            try:
                embed_result = await self._llm_client.embed_texts([c.redacted_text for c in chunks])
                if len(embed_result.embeddings) == len(chunks):
                    embeddings = embed_result.embeddings
                    indexing_mode = "hybrid"
            except LLMProviderError as exc:
                logger.warning(
                    "Embedding generation failed (status=%s); indexing in lexical-fallback mode.",
                    exc.status_code,
                )

        storage_filename = _persist_isolated_upload(
            upload_dir=self._upload_dir,
            document_id=doc_id,
            extension=ext,
            content_bytes=content_bytes,
        )

        vault_doc = VaultDocument(
            id=doc_id,
            filename=safe_filename,
            document_type=doc_type,
            content_type=normalized_mime,
            size_bytes=len(content_bytes),
            sha256_hash=sha256_hash,
            chunk_count=len(chunks),
            indexing_mode=indexing_mode,
            injection_detected=any_injection,
            metadata=metadata,
            created_at=datetime.now(UTC),
        )

        await self._vector_store.upsert_chunks(chunks, embeddings=embeddings)
        await self._document_repo.save_document(vault_doc, storage_filename=storage_filename)

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        self._observability.record_document_ingestion(
            document_type=doc_type,
            chunk_count=len(chunks),
            indexing_mode=indexing_mode,
            injection_detected=any_injection,
            latency_ms=elapsed_ms,
        )

        logger.info(
            "Document ingested (doc_id=%s, type=%s, chunks=%d, mode=%s, pii_masked=%d, inj=%s)",
            doc_id,
            doc_type,
            len(chunks),
            indexing_mode,
            pii_session.redacted_count,
            any_injection,
        )
        return vault_doc
