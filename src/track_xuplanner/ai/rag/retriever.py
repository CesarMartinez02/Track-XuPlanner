"""Hybrid RAG retriever with mandatory verifiable citations and keyless fallback (`RF-06`)."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Sequence
from typing import Any

from track_xuplanner.adapters.vector_store.sqlite_hybrid_store import tokenize_for_bm25
from track_xuplanner.ai.guardrails.injection_guard import (
    sanitize_user_query,
    wrap_untrusted_chunk,
)
from track_xuplanner.ai.guardrails.pii_redactor import PIIRedactionSession
from track_xuplanner.ai.prompt_registry import PromptRegistry, get_default_prompt_registry
from track_xuplanner.core.observability import (
    ObservabilityRegistry,
    get_default_observability_registry,
)
from track_xuplanner.domain.models import (
    DEGRADED_RAG_WARNING,
    NO_DOCUMENT_EVIDENCE_RESPONSE,
    DocumentCitation,
    IndexingMode,
    RagAnswer,
    ScoredChunk,
)
from track_xuplanner.domain.ports import (
    DocumentRepository,
    LLMClient,
    LLMProviderError,
    VectorStore,
)

logger = logging.getLogger(__name__)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def _build_citation(scored: ScoredChunk, *, max_excerpt_chars: int = 240) -> DocumentCitation:
    compact = " ".join(scored.chunk.text.split())
    excerpt = (
        compact if len(compact) <= max_excerpt_chars else compact[: max_excerpt_chars - 3] + "..."
    )
    return DocumentCitation(
        document_id=scored.chunk.document_id,
        filename=scored.chunk.filename,
        chunk_id=scored.chunk.id,
        chunk_index=scored.chunk.chunk_index,
        page_number=scored.chunk.page_number,
        excerpt=excerpt,
        score=scored.score,
    )


def _build_extractive_fallback_answer(
    question: str,
    retrieved: Sequence[ScoredChunk],
) -> tuple[str, list[DocumentCitation]]:
    """Construct a zero-hallucination extractive answer with citations when no LLM key is active."""
    q_tokens = set(tokenize_for_bm25(question))
    selected_sentences: list[str] = []
    used_scored: list[ScoredChunk] = []

    for item in retrieved[:3]:
        raw_sentences = [
            s.strip()
            for s in re.split(r"(?<=[\.\!\?\n])\s+", item.chunk.text)
            if s and len(s.strip()) >= 6
        ]
        if not raw_sentences:
            raw_sentences = [item.chunk.text.strip()]

        best_sentence = max(
            raw_sentences,
            key=lambda s: len(q_tokens.intersection(tokenize_for_bm25(s))),
        )
        page_tag = f", pág. {item.chunk.page_number}" if item.chunk.page_number else ""
        selected_sentences.append(f'Según [{item.chunk.filename}{page_tag}]: "{best_sentence}"')
        used_scored.append(item)

    citations = [_build_citation(sc) for sc in used_scored]
    return "\n".join(selected_sentences), citations


class HybridRagRetriever:
    """Executes guarded hybrid RAG queries with mandatory source citations (`RF-06`)."""

    def __init__(
        self,
        *,
        vector_store: VectorStore,
        document_repo: DocumentRepository,
        enable_pii_redaction: bool = True,
        known_addresses: Sequence[str] = (),
        llm_client: LLMClient | None = None,
        prompt_registry: PromptRegistry | None = None,
        observability: ObservabilityRegistry | None = None,
    ) -> None:
        self._vector_store = vector_store
        self._document_repo = document_repo
        self._enable_pii_redaction = enable_pii_redaction
        self._known_addresses = tuple(known_addresses)
        self._llm_client = llm_client
        self._prompt_registry = prompt_registry or get_default_prompt_registry()
        self._observability = observability or get_default_observability_registry()

    async def _maybe_backfill_pending_embeddings(
        self,
        *,
        document_ids: Sequence[str] | None,
    ) -> None:
        """Lazily upgrade lexical-only chunks to hybrid vectors when a Gemini key becomes active."""
        if self._llm_client is None:
            return
        pending = await self._vector_store.list_chunks_without_embeddings(document_ids=document_ids)
        if not pending:
            return
        try:
            embed_res = await self._llm_client.embed_texts([c.redacted_text for c in pending])
            if len(embed_res.embeddings) == len(pending):
                mapping = {chunk.id: embed_res.embeddings[idx] for idx, chunk in enumerate(pending)}
                upgraded_docs = await self._vector_store.backfill_embeddings(mapping)
                for doc_id in upgraded_docs:
                    await self._document_repo.update_indexing_mode(
                        doc_id,
                        indexing_mode="hybrid",
                    )
        except LLMProviderError as exc:
            logger.warning(
                "Lazy embedding backfill skipped due to upstream error (status=%s).",
                exc.status_code,
            )

    async def query(
        self,
        question: str,
        *,
        top_k: int = 4,
        document_ids: Sequence[str] | None = None,
    ) -> RagAnswer:
        """Answer a user question grounded strictly in indexed documents with explicit citations."""
        started = time.perf_counter()
        sanitized_q = sanitize_user_query(question)
        pii_session = PIIRedactionSession(
            enabled=self._enable_pii_redaction,
            known_addresses=self._known_addresses,
        )
        redacted_question = pii_session.redact(sanitized_q.clean_text)

        degraded = self._llm_client is None
        indexing_mode: IndexingMode = "lexical-fallback" if degraded else "hybrid"
        query_embedding: list[float] | None = None

        if self._llm_client is not None:
            await self._maybe_backfill_pending_embeddings(document_ids=document_ids)
            try:
                emb_res = await self._llm_client.embed_texts([redacted_question])
                if emb_res.embeddings:
                    query_embedding = emb_res.embeddings[0]
            except LLMProviderError as exc:
                logger.warning(
                    "Query embedding failed (status=%s); falling back to lexical BM25 retrieval.",
                    exc.status_code,
                )
                degraded = True
                indexing_mode = "lexical-fallback"

        retrieved = await self._vector_store.search(
            sanitized_q.clean_text,
            query_embedding=query_embedding,
            top_k=top_k,
            document_ids=document_ids,
        )

        if not retrieved:
            ans_empty = RagAnswer(
                answer=NO_DOCUMENT_EVIDENCE_RESPONSE,
                found_in_documents=False,
                citations=[],
                indexing_mode=indexing_mode,
                degraded=degraded,
                warning=DEGRADED_RAG_WARNING if degraded else None,
            )
            self._observability.record_rag_query(
                prompt_version="lexical_extractive@v1" if degraded else "rag_qa@v1",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                degraded=degraded,
                found_in_documents=False,
                citations_count=0,
            )
            return ans_empty

        if self._llm_client is None or degraded:
            extractive_text, citations = _build_extractive_fallback_answer(
                sanitized_q.clean_text,
                retrieved,
            )
            ans_fb = RagAnswer(
                answer=extractive_text,
                found_in_documents=True,
                citations=citations,
                indexing_mode="lexical-fallback",
                degraded=True,
                warning=DEGRADED_RAG_WARNING,
            )
            self._observability.record_rag_query(
                prompt_version="lexical_extractive@v1",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                degraded=True,
                found_in_documents=True,
                citations_count=len(citations),
            )
            return ans_fb

        # Build PII-redacted, injection-fenced context for Gemini synthesis
        fenced_blocks: list[str] = []
        by_chunk_id: dict[str, ScoredChunk] = {}
        for item in retrieved:
            by_chunk_id[item.chunk.id] = item
            redacted_chunk_body = pii_session.redact(item.chunk.text)
            fenced_blocks.append(
                wrap_untrusted_chunk(
                    chunk_id=item.chunk.id,
                    filename=item.chunk.filename,
                    page_number=item.chunk.page_number,
                    redacted_text=redacted_chunk_body,
                )
            )

        template = self._prompt_registry.get("rag_qa", version="v1")
        prompt = template.render_user_prompt(
            fenced_chunks="\n\n".join(fenced_blocks),
            redacted_question=redacted_question,
        )

        try:
            gen_res = await self._llm_client.generate_text(
                prompt,
                tier=template.model_tier,
                system_instruction=template.render_system_instruction(),
                max_output_tokens=template.max_output_tokens,
            )
            parsed_ans = self._parse_grounded_llm_response(
                raw_text=gen_res.text,
                retrieved=retrieved,
                by_chunk_id=by_chunk_id,
                pii_session=pii_session,
            )
            self._observability.record_rag_query(
                prompt_version=template.prompt_id,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                degraded=False,
                found_in_documents=parsed_ans.found_in_documents,
                citations_count=len(parsed_ans.citations),
                token_usage=gen_res.usage,
            )
            return parsed_ans
        except LLMProviderError as exc:
            logger.warning(
                "LLM synthesis failed (status=%s); returning extractive fallback with citations.",
                exc.status_code,
            )
            extractive_text, citations = _build_extractive_fallback_answer(
                sanitized_q.clean_text,
                retrieved,
            )
            ans_err_fb = RagAnswer(
                answer=extractive_text,
                found_in_documents=True,
                citations=citations,
                indexing_mode="hybrid",
                degraded=True,
                warning=DEGRADED_RAG_WARNING,
            )
            self._observability.record_rag_query(
                prompt_version=template.prompt_id,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                degraded=True,
                found_in_documents=True,
                citations_count=len(citations),
            )
            return ans_err_fb

    @staticmethod
    def _parse_grounded_llm_response(
        *,
        raw_text: str,
        retrieved: Sequence[ScoredChunk],
        by_chunk_id: dict[str, ScoredChunk],
        pii_session: PIIRedactionSession,
    ) -> RagAnswer:
        match = _JSON_OBJECT_RE.search(raw_text)
        if match:
            try:
                parsed: dict[str, Any] = json.loads(match.group(0))
                found = bool(parsed.get("found", False))
                ans_raw = str(parsed.get("answer") or "").strip()
                if not found or not ans_raw or NO_DOCUMENT_EVIDENCE_RESPONSE in ans_raw.casefold():
                    return RagAnswer(
                        answer=NO_DOCUMENT_EVIDENCE_RESPONSE,
                        found_in_documents=False,
                        citations=[],
                        indexing_mode="hybrid",
                        degraded=False,
                    )

                raw_ids = parsed.get("cited_chunk_ids")
                cited_scored: list[ScoredChunk] = []
                if isinstance(raw_ids, list):
                    for cid in raw_ids:
                        cid_str = str(cid)
                        if cid_str in by_chunk_id and by_chunk_id[cid_str] not in cited_scored:
                            cited_scored.append(by_chunk_id[cid_str])

                if not cited_scored:
                    cited_scored = [retrieved[0]]

                restored_answer = pii_session.restore(ans_raw)
                citations = [_build_citation(sc) for sc in cited_scored]
                return RagAnswer(
                    answer=restored_answer,
                    found_in_documents=True,
                    citations=citations,
                    indexing_mode="hybrid",
                    degraded=False,
                )
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

        # Non-JSON plain text fallback from LLM: check abstention phrase first
        cleaned_raw = raw_text.strip()
        if not cleaned_raw or NO_DOCUMENT_EVIDENCE_RESPONSE in cleaned_raw.casefold():
            return RagAnswer(
                answer=NO_DOCUMENT_EVIDENCE_RESPONSE,
                found_in_documents=False,
                citations=[],
                indexing_mode="hybrid",
                degraded=False,
            )

        return RagAnswer(
            answer=pii_session.restore(cleaned_raw),
            found_in_documents=True,
            citations=[_build_citation(retrieved[0])],
            indexing_mode="hybrid",
            degraded=False,
        )
