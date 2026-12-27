"""SQLite-backed hybrid semantic (cosine) + lexical (Okapi BM25 + RRF) store (`RF-05`, `RF-06`)."""

from __future__ import annotations

import array
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import aiosqlite

from track_xuplanner.domain.models import DocumentChunk, ScoredChunk

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = frozenset(
    {
        "el",
        "la",
        "los",
        "las",
        "un",
        "una",
        "unos",
        "unas",
        "de",
        "del",
        "al",
        "en",
        "por",
        "para",
        "con",
        "sin",
        "sobre",
        "entre",
        "que",
        "cual",
        "cuales",
        "como",
        "cuando",
        "donde",
        "es",
        "son",
        "fue",
        "ser",
        "esta",
        "este",
        "estos",
        "estas",
        "mi",
        "mis",
        "tu",
        "tus",
        "su",
        "sus",
        "me",
        "te",
        "se",
        "lo",
        "le",
        "si",
        "ya",
        "mas",
        "pero",
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "when",
        "where",
        "which",
        "who",
        "how",
        "are",
        "was",
        "were",
        "your",
        "my",
        "our",
        "can",
        "will",
    }
)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _light_stem(token: str) -> str:
    if len(token) > 6 and token.endswith("ciones"):
        return token[:-6] + "cion"
    if len(token) > 5 and token.endswith("mente"):
        return token[:-5]
    if len(token) > 5 and token.endswith("es") and token[-3] not in "aeiou":
        return token[:-2]
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize_for_bm25(text: str) -> list[str]:
    """Normalize, strip accents, remove stopwords, and lightly stem ES/EN search tokens."""
    normalized = _strip_accents(text.casefold())
    raw_tokens = _TOKEN_RE.findall(normalized)
    return [_light_stem(tok) for tok in raw_tokens if tok not in _STOPWORDS]


def _pack_vector(values: Sequence[float]) -> tuple[bytes, float]:
    arr = array.array("f", (float(v) for v in values))
    norm = math.sqrt(sum(x * x for x in arr))
    return arr.tobytes(), norm


def _cosine_similarity(
    query_vec: Sequence[float],
    query_norm: float,
    blob: bytes,
    doc_norm: float,
) -> float:
    if query_norm <= 1e-9 or doc_norm <= 1e-9:
        return 0.0
    doc_arr = array.array("f")
    doc_arr.frombytes(blob)
    if len(doc_arr) != len(query_vec):
        return 0.0
    dot = sum(q * d for q, d in zip(query_vec, doc_arr, strict=True))
    return max(0.0, min(1.0, dot / (query_norm * doc_norm)))


class SqliteHybridVectorStore:
    """Persistent local hybrid vector + BM25 store stored under `VECTOR_STORE_DIR`."""

    def __init__(
        self,
        store_dir: str | Path,
        *,
        db_filename: str = "hybrid_chunks.sqlite3",
        min_semantic_threshold: float = 0.48,
    ) -> None:
        base_dir = Path(store_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = base_dir / db_filename
        self._min_semantic_threshold = min_semantic_threshold
        self._initialized = False

    async def _ensure_schema(self) -> None:
        if self._initialized and self._db_path.exists():
            return
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self._db_path) as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hybrid_chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER,
                    text TEXT NOT NULL,
                    redacted_text TEXT NOT NULL,
                    embedding_blob BLOB,
                    embedding_norm REAL
                )
                """
            )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_hybrid_chunks_doc_id ON hybrid_chunks(document_id)"
            )
            await conn.commit()
        self._initialized = True

    async def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        *,
        embeddings: Sequence[Sequence[float]] | None = None,
    ) -> None:
        if not chunks:
            return
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError("embeddings count must match chunks count when provided.")

        await self._ensure_schema()
        rows_to_insert: list[tuple[object, ...]] = []
        for idx, chunk in enumerate(chunks):
            blob: bytes | None = None
            norm: float | None = None
            if embeddings is not None:
                blob, norm = _pack_vector(embeddings[idx])
            rows_to_insert.append(
                (
                    chunk.id,
                    chunk.document_id,
                    chunk.filename,
                    chunk.chunk_index,
                    chunk.page_number,
                    chunk.text,
                    chunk.redacted_text,
                    blob,
                    norm,
                )
            )

        async with aiosqlite.connect(self._db_path) as conn:
            await conn.executemany(
                """
                INSERT OR REPLACE INTO hybrid_chunks (
                    id, document_id, filename, chunk_index, page_number,
                    text, redacted_text, embedding_blob, embedding_norm
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            await conn.commit()

    async def list_chunks_without_embeddings(
        self,
        *,
        document_ids: Sequence[str] | None = None,
    ) -> list[DocumentChunk]:
        await self._ensure_schema()
        allowed_docs = set(document_ids) if document_ids else None

        async with aiosqlite.connect(self._db_path) as conn:
            cursor = await conn.execute(
                "SELECT id, document_id, filename, chunk_index, page_number, text, redacted_text "
                "FROM hybrid_chunks WHERE embedding_blob IS NULL "
                "ORDER BY document_id, chunk_index ASC"
            )
            rows = await cursor.fetchall()

        return [
            DocumentChunk(
                id=str(r[0]),
                document_id=str(r[1]),
                filename=str(r[2]),
                chunk_index=int(r[3]),
                page_number=int(r[4]) if r[4] is not None else None,
                text=str(r[5]),
                redacted_text=str(r[6]),
            )
            for r in rows
            if allowed_docs is None or str(r[1]) in allowed_docs
        ]

    async def backfill_embeddings(
        self,
        chunk_embeddings: Mapping[str, Sequence[float]],
    ) -> set[str]:
        """Store newly computed embeddings and return document IDs now fully vectorized."""
        if not chunk_embeddings:
            return set()
        await self._ensure_schema()

        updates: list[tuple[bytes, float, str]] = []
        for chunk_id, vec in chunk_embeddings.items():
            blob, norm = _pack_vector(vec)
            updates.append((blob, norm, chunk_id))

        upgraded_docs: set[str] = set()
        touched_doc_ids: set[str] = set()
        async with aiosqlite.connect(self._db_path) as conn:
            await conn.executemany(
                "UPDATE hybrid_chunks SET embedding_blob = ?, embedding_norm = ? WHERE id = ?",
                updates,
            )
            await conn.commit()

            for chunk_id in chunk_embeddings:
                cursor = await conn.execute(
                    "SELECT document_id FROM hybrid_chunks WHERE id = ?",
                    (chunk_id,),
                )
                doc_row = await cursor.fetchone()
                if doc_row is not None:
                    touched_doc_ids.add(str(doc_row[0]))

            for doc_id in touched_doc_ids:
                rem_cursor = await conn.execute(
                    "SELECT COUNT(*) FROM hybrid_chunks "
                    "WHERE document_id = ? AND embedding_blob IS NULL",
                    (doc_id,),
                )
                rem_row = await rem_cursor.fetchone()
                if rem_row is not None and int(rem_row[0]) == 0:
                    upgraded_docs.add(doc_id)

        return upgraded_docs

    async def delete_by_document_id(self, document_id: str) -> None:
        await self._ensure_schema()
        async with aiosqlite.connect(self._db_path) as conn:
            await conn.execute(
                "DELETE FROM hybrid_chunks WHERE document_id = ?",
                (document_id,),
            )
            await conn.commit()

    async def search(
        self,
        query_text: str,
        *,
        query_embedding: Sequence[float] | None = None,
        top_k: int = 4,
        document_ids: Sequence[str] | None = None,
    ) -> list[ScoredChunk]:
        """Rank chunks using Hybrid RRF (BM25 + cosine) when vectors exist, or pure BM25 fallback."""
        await self._ensure_schema()
        safe_k = max(1, min(top_k, 20))
        allowed_docs = set(document_ids) if document_ids else None

        async with aiosqlite.connect(self._db_path) as conn:
            cursor = await conn.execute(
                "SELECT id, document_id, filename, chunk_index, page_number, "
                "text, redacted_text, embedding_blob, embedding_norm FROM hybrid_chunks"
            )
            all_rows = await cursor.fetchall()

        rows = [
            row
            for row in all_rows
            if allowed_docs is None or str(row[1]) in allowed_docs
        ]

        if not rows:
            return []

        chunks: list[DocumentChunk] = []
        blobs: list[tuple[bytes | None, float]] = []
        tokenized_docs: list[list[str]] = []

        for row in rows:
            chunk = DocumentChunk(
                id=str(row[0]),
                document_id=str(row[1]),
                filename=str(row[2]),
                chunk_index=int(row[3]),
                page_number=int(row[4]) if row[4] is not None else None,
                text=str(row[5]),
                redacted_text=str(row[6]),
            )
            chunks.append(chunk)
            blobs.append((row[7], float(row[8]) if row[8] is not None else 0.0))
            # Tokenize on local text + filename so queries matching ticket names or terms hit cleanly
            tokenized_docs.append(tokenize_for_bm25(f"{chunk.filename} {chunk.text}"))

        query_tokens = tokenize_for_bm25(query_text)
        bm25_scores = self._compute_bm25_scores(query_tokens, tokenized_docs)

        semantic_scores = [0.0] * len(chunks)
        has_any_semantic = False
        if query_embedding is not None:
            q_norm = math.sqrt(sum(float(v) * float(v) for v in query_embedding))
            for idx, (blob, doc_norm) in enumerate(blobs):
                if blob is not None and doc_norm > 0.0:
                    has_any_semantic = True
                    semantic_scores[idx] = _cosine_similarity(
                        query_embedding,
                        q_norm,
                        blob,
                        doc_norm,
                    )

        # Pure lexical fallback mode (when no query embedding or no indexed vectors exist)
        if query_embedding is None or not has_any_semantic:
            lexical_hits = [
                ScoredChunk(
                    chunk=chunks[idx],
                    score=round(bm25_scores[idx], 4),
                    semantic_score=0.0,
                    lexical_score=round(bm25_scores[idx], 4),
                )
                for idx in range(len(chunks))
                if bm25_scores[idx] > 0.0
            ]
            lexical_hits.sort(key=lambda item: item.score, reverse=True)
            return lexical_hits[:safe_k]

        # Hybrid Reciprocal Rank Fusion (RRF) + Score Gating
        rrf_k = 60.0
        lex_order = sorted(
            (idx for idx in range(len(chunks)) if bm25_scores[idx] > 0.0),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )
        sem_order = sorted(
            (idx for idx in range(len(chunks)) if semantic_scores[idx] >= self._min_semantic_threshold),
            key=lambda i: semantic_scores[i],
            reverse=True,
        )

        lex_ranks = {idx: rank + 1 for rank, idx in enumerate(lex_order)}
        sem_ranks = {idx: rank + 1 for rank, idx in enumerate(sem_order)}
        max_bm25 = max(bm25_scores, default=0.0)

        results: list[ScoredChunk] = []
        for idx in range(len(chunks)):
            in_lex = idx in lex_ranks
            in_sem = idx in sem_ranks
            if not in_lex and not in_sem:
                continue

            rrf_score = 0.0
            if in_lex:
                rrf_score += 1.0 / (rrf_k + lex_ranks[idx])
            if in_sem:
                rrf_score += 1.0 / (rrf_k + sem_ranks[idx])

            norm_bm25 = (bm25_scores[idx] / max_bm25) if max_bm25 > 0.0 else 0.0
            combined = 0.55 * semantic_scores[idx] + 0.35 * norm_bm25 + 6.0 * rrf_score
            results.append(
                ScoredChunk(
                    chunk=chunks[idx],
                    score=round(combined, 4),
                    semantic_score=round(semantic_scores[idx], 4),
                    lexical_score=round(bm25_scores[idx], 4),
                )
            )

        results.sort(key=lambda item: item.score, reverse=True)
        return results[:safe_k]

    @staticmethod
    def _compute_bm25_scores(
        query_tokens: list[str],
        tokenized_docs: list[list[str]],
    ) -> list[float]:
        num_docs = len(tokenized_docs)
        if not query_tokens or num_docs == 0:
            return [0.0] * num_docs

        doc_lengths = [len(doc) for doc in tokenized_docs]
        avg_dl = sum(doc_lengths) / max(1, num_docs)
        if avg_dl <= 0.0:
            return [0.0] * num_docs

        term_freqs = [Counter(doc) for doc in tokenized_docs]
        unique_q = list(dict.fromkeys(query_tokens))
        doc_freqs = {
            term: sum(1 for tf in term_freqs if term in tf)
            for term in unique_q
        }

        k1 = 1.5
        b = 0.75
        scores = [0.0] * num_docs

        for term in unique_q:
            df = doc_freqs[term]
            if df == 0:
                continue
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            for idx, tf_map in enumerate(term_freqs):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = doc_lengths[idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
                scores[idx] += idf * ((tf * (k1 + 1.0)) / denom)

        return scores
