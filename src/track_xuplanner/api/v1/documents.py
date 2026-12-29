"""REST v1 endpoints for the Reservation/Ticket Document Vault and Hybrid RAG (`RF-04..06`)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Response, UploadFile, status
from pydantic import BaseModel, Field

from track_xuplanner.ai.rag.ingestion import DocumentIngestionService, remove_stored_upload
from track_xuplanner.ai.rag.retriever import HybridRagRetriever
from track_xuplanner.api.deps import (
    get_app_settings,
    get_document_repository,
    get_location_repository,
    get_observability_registry,
    get_optional_llm_client,
    get_vector_store,
)
from track_xuplanner.core.config import Settings
from track_xuplanner.core.observability import ObservabilityRegistry
from track_xuplanner.domain.models import RagAnswer, VaultDocument
from track_xuplanner.domain.ports import (
    DocumentRepository,
    EntityNotFoundError,
    LLMClient,
    LocationRepository,
    UploadTooLargeError,
    VectorStore,
)

router = APIRouter(prefix="/documents", tags=["documents"])


class DocumentQueryRequest(BaseModel):
    """Payload to query the user's reservation and policy vault (`RF-06`)."""

    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)
    document_ids: list[str] | None = None


async def _load_known_private_addresses(location_repo: LocationRepository) -> list[str]:
    locations = await location_repo.list_all()
    return [loc.address_private for loc in locations if loc.address_private]


@router.post(
    "",
    response_model=VaultDocument,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a reservation, ticket, pass, or policy (PDF/text)",
)
async def upload_document(
    file: Annotated[UploadFile, File(description="PDF or UTF-8 plain-text/markdown document.")],
    settings: Annotated[Settings, Depends(get_app_settings)],
    document_repo: Annotated[DocumentRepository, Depends(get_document_repository)],
    location_repo: Annotated[LocationRepository, Depends(get_location_repository)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    llm_client: Annotated[LLMClient | None, Depends(get_optional_llm_client)],
    observability: Annotated[ObservabilityRegistry, Depends(get_observability_registry)],
) -> VaultDocument:
    """Validate upload safety, extract metadata, mask PII, and index chunks (`RF-04`, `RF-05`)."""
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise UploadTooLargeError(
            f"Uploaded file exceeds the maximum allowed size of {settings.max_upload_size_mb} MB."
        )

    known_addresses = await _load_known_private_addresses(location_repo)
    service = DocumentIngestionService(
        document_repo=document_repo,
        vector_store=vector_store,
        upload_dir=settings.upload_dir,
        max_upload_size_mb=settings.max_upload_size_mb,
        enable_pii_redaction=settings.enable_pii_redaction,
        known_addresses=known_addresses,
        llm_client=llm_client,
        observability=observability,
    )
    return await service.ingest(
        raw_filename=file.filename,
        content_type=file.content_type,
        content_bytes=raw_bytes,
    )


@router.get(
    "",
    response_model=list[VaultDocument],
    summary="List all indexed vault documents and their extracted metadata",
)
async def list_documents(
    document_repo: Annotated[DocumentRepository, Depends(get_document_repository)],
) -> list[VaultDocument]:
    """Return all user vault documents ordered from newest to oldest."""
    return await document_repo.list_documents()


@router.get(
    "/{document_id}",
    response_model=VaultDocument,
    summary="Get metadata and indexing status of a single vault document",
)
async def get_document(
    document_id: str,
    document_repo: Annotated[DocumentRepository, Depends(get_document_repository)],
) -> VaultDocument:
    """Retrieve a single vault document by ID."""
    found = await document_repo.get_document(document_id)
    if found is None:
        raise EntityNotFoundError(f"Document '{document_id}' was not found.")
    return found


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a vault document, its indexed chunks, and its local file",
)
async def delete_document(
    document_id: str,
    settings: Annotated[Settings, Depends(get_app_settings)],
    document_repo: Annotated[DocumentRepository, Depends(get_document_repository)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
) -> Response:
    """Remove document record, hybrid vector chunks, and isolated disk file (`RSEC-07`)."""
    storage_filename = await document_repo.delete_document(document_id)
    await vector_store.delete_by_document_id(document_id)
    remove_stored_upload(upload_dir=settings.upload_dir, storage_filename=storage_filename)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/query",
    response_model=RagAnswer,
    summary="Query indexed documents with verifiable citations or explicit non-existence",
)
async def query_documents(
    payload: DocumentQueryRequest,
    settings: Annotated[Settings, Depends(get_app_settings)],
    document_repo: Annotated[DocumentRepository, Depends(get_document_repository)],
    location_repo: Annotated[LocationRepository, Depends(get_location_repository)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    llm_client: Annotated[LLMClient | None, Depends(get_optional_llm_client)],
    observability: Annotated[ObservabilityRegistry, Depends(get_observability_registry)],
) -> RagAnswer:
    """Execute guarded Hybrid RAG (or BM25 extractive fallback when keyless) (`RF-06`)."""
    known_addresses = await _load_known_private_addresses(location_repo)
    retriever = HybridRagRetriever(
        vector_store=vector_store,
        document_repo=document_repo,
        enable_pii_redaction=settings.enable_pii_redaction,
        known_addresses=known_addresses,
        llm_client=llm_client,
        observability=observability,
    )
    return await retriever.query(
        payload.question,
        top_k=payload.top_k,
        document_ids=payload.document_ids,
    )
