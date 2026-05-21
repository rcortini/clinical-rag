"""Retrieval module: embed a query and return the most similar chunks.

Two-stage pipeline (reranking is opt-in via RERANK_ENABLED env var or the flag):
  1. ANN search  — cosine similarity over the HNSW index, returns top_k * 3 candidates
  2. Reranking   — Voyage voyage-rerank-2.5 cross-encoder narrows to top_k

Without reranking, only stage 1 runs and top_k chunks are returned directly.

Metadata filters (source_type, year_min/max, phase) are applied as SQL WHERE
predicates before the ANN scan, so the index is traversed only over matching rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import psycopg
import structlog
from pgvector.psycopg import register_vector  # type: ignore[import-untyped]
from psycopg.rows import dict_row
from voyageai.client import Client as VoyageClient

from clinical_rag.ingestion import embed_texts
from clinical_rag.models import ChunkMetadata, RetrievalFilter, RetrievedChunk

log: structlog.stdlib.BoundLogger = structlog.get_logger(__name__)

_DEFAULT_VOYAGE_MODEL = "voyage-3-large"
_DEFAULT_RERANK_MODEL = "voyage-rerank-2.5"
_DEFAULT_TOP_K = 10
_DEFAULT_EF_SEARCH = 100   # pgvector default is 40; higher → better recall
_RERANK_PREFETCH_MULT = 3  # fetch this multiple when reranking, then narrow


# ── SQL helpers ───────────────────────────────────────────────────────────────


def _build_where(filters: RetrievalFilter) -> tuple[str, list[Any]]:
    """Return (WHERE clause SQL, positional params).

    The embedding vector is NOT included — callers splice it in separately.
    Numeric year comparison uses NULLIF to skip rows with missing/non-numeric years.
    """
    conditions: list[str] = []
    params: list[Any] = []

    if filters.source_type is not None:
        conditions.append("source_type = %s")
        params.append(filters.source_type)

    if filters.year_min is not None:
        conditions.append("NULLIF(metadata->>'year', '')::integer >= %s")
        params.append(filters.year_min)

    if filters.year_max is not None:
        conditions.append("NULLIF(metadata->>'year', '')::integer <= %s")
        params.append(filters.year_max)

    if filters.phase is not None:
        conditions.append("metadata->>'phase' ILIKE %s")
        params.append(f"%{filters.phase}%")

    where_sql = "WHERE " + " AND ".join(conditions) if conditions else ""
    return where_sql, params


def _row_to_chunk(row: dict[str, Any]) -> RetrievedChunk:
    metadata = ChunkMetadata.model_validate(row["metadata"])
    return RetrievedChunk(
        chunk_id=row["chunk_id"],
        source_type=row["source_type"],
        source_id=row["source_id"],
        section=row["section"],
        content=row["content"],
        score=float(row["score"]),
        metadata=metadata,
    )


def _run_query(
    conn: psycopg.Connection[Any],
    query_vec: np.ndarray[Any, np.dtype[np.float32]],
    filters: RetrievalFilter,
    top_k: int,
    ef_search: int,
) -> list[RetrievedChunk]:
    """Execute the ANN similarity query and return results as RetrievedChunks."""
    where_sql, filter_params = _build_where(filters)

    # query_vec appears twice: once in SELECT (score) and once in ORDER BY.
    # Parameter order: [score_vec, *filter_params, order_vec, limit]
    sql = f"""
        SELECT
            chunk_id,
            source_type,
            source_id,
            section,
            content,
            metadata,
            (1 - (embedding <=> %s))::double precision AS score
        FROM chunks
        {where_sql}
        ORDER BY embedding <=> %s
        LIMIT %s
    """
    all_params: list[Any] = [query_vec, *filter_params, query_vec, top_k]

    with conn.cursor(row_factory=dict_row) as cur:
        # SET does not accept parameterized values in Postgres; ef_search is int so safe.
        cur.execute(f"SET hnsw.ef_search = {int(ef_search)}")
        cur.execute(sql, all_params)
        rows: list[dict[str, Any]] = cur.fetchall()

    log.debug("query_returned", rows=len(rows), top_k=top_k)
    return [_row_to_chunk(r) for r in rows]


# ── Reranking ─────────────────────────────────────────────────────────────────


def _rerank_chunks(
    query: str,
    candidates: list[RetrievedChunk],
    *,
    voyage_client: VoyageClient,
    model: str = _DEFAULT_RERANK_MODEL,
    top_k: int,
) -> list[RetrievedChunk]:
    """Rerank *candidates* with a Voyage cross-encoder, return top_k."""
    if not candidates:
        return candidates

    documents = [c.content for c in candidates]
    result = voyage_client.rerank(
        query=query,
        documents=documents,
        model=model,
        top_k=top_k,
    )

    reranked: list[RetrievedChunk] = []
    for item in result.results:
        original = candidates[item.index]
        reranked.append(
            RetrievedChunk(
                chunk_id=original.chunk_id,
                source_type=original.source_type,
                source_id=original.source_id,
                section=original.section,
                content=original.content,
                score=float(item.relevance_score),
                metadata=original.metadata,
            )
        )

    log.info(
        "rerank_complete",
        candidates=len(candidates),
        returned=len(reranked),
        total_tokens=result.total_tokens,
    )
    return reranked


# ── Public API ────────────────────────────────────────────────────────────────


def retrieve(
    query: str,
    *,
    db_url: str,
    voyage_api_key: str,
    top_k: int = _DEFAULT_TOP_K,
    filters: RetrievalFilter | None = None,
    rerank: bool = False,
    rerank_model: str = _DEFAULT_RERANK_MODEL,
    voyage_model: str = _DEFAULT_VOYAGE_MODEL,
    ef_search: int = _DEFAULT_EF_SEARCH,
    _voyage_client: VoyageClient | None = None,
    _conn: psycopg.Connection[Any] | None = None,
) -> list[RetrievedChunk]:
    """Retrieve the top_k most relevant chunks for *query*.

    Args:
        query: Natural-language question.
        db_url: psycopg connection string for the pgvector database.
        voyage_api_key: Voyage AI key (used if _voyage_client not supplied).
        top_k: Number of chunks to return.
        filters: Optional metadata constraints applied as SQL WHERE predicates.
        rerank: If True, retrieve top_k * _RERANK_PREFETCH_MULT candidates then
                rerank with voyage-rerank-2.5 to obtain the final top_k.
        rerank_model: Voyage reranking model name.
        voyage_model: Voyage embedding model name.
        ef_search: HNSW ef_search parameter (higher → better recall, slower).
        _voyage_client: Injectable Voyage client (avoids real API calls in tests).
        _conn: Injectable psycopg connection (avoids real DB in tests).
    """
    client = _voyage_client or VoyageClient(api_key=voyage_api_key)
    _filters = filters or RetrievalFilter()

    # Embed with input_type="query" — Voyage uses different instruction tuning
    # for queries vs. documents when using instruction-following models.
    query_embedding = embed_texts(
        [query],
        voyage_client=client,
        model=voyage_model,
        input_type="query",
    )[0]
    query_vec: np.ndarray[Any, np.dtype[np.float32]] = np.array(
        query_embedding, dtype=np.float32
    )

    # Over-fetch when reranking so the cross-encoder sees a diverse candidate set.
    ann_k = top_k * _RERANK_PREFETCH_MULT if rerank else top_k

    log.info(
        "retrieval_start",
        top_k=top_k,
        ann_k=ann_k,
        rerank=rerank,
        filters=_filters.model_dump(exclude_none=True),
    )

    if _conn is not None:
        candidates = _run_query(_conn, query_vec, _filters, top_k=ann_k, ef_search=ef_search)
    else:
        with psycopg.connect(db_url) as conn:
            register_vector(conn)
            candidates = _run_query(conn, query_vec, _filters, top_k=ann_k, ef_search=ef_search)

    if rerank and candidates:
        return _rerank_chunks(
            query, candidates, voyage_client=client, model=rerank_model, top_k=top_k
        )

    return candidates[:top_k]
