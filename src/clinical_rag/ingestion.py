"""Ingestion: embed processed chunks with Voyage AI and upsert into pgvector.

Pipeline:
  data/processed/chunks.jsonl
    → embed with voyage-3-large (1024 dims)
    → upsert into chunks table (ON CONFLICT chunk_id DO UPDATE)

The table and HNSW index are created on first run if absent. Re-running is safe:
existing rows are overwritten with refreshed embeddings.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, cast

import numpy as np
import psycopg
import structlog
from pgvector.psycopg import register_vector  # type: ignore[import-untyped]
from psycopg.types.json import Jsonb
from voyageai.client import Client as VoyageClient

from clinical_rag.models import ProcessedChunk

log: structlog.stdlib.BoundLogger = structlog.get_logger(__name__)

# ── SQL ───────────────────────────────────────────────────────────────────────

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id    TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    source_id   TEXT NOT NULL,
    section     TEXT,
    content     TEXT NOT NULL,
    metadata    JSONB NOT NULL DEFAULT '{}',
    embedding   VECTOR(1024) NOT NULL
)
"""

# HNSW with cosine distance.
# m=16 / ef_construction=64 are solid defaults for this scale (~200 rows).
# Raise ef_search at query time (default 40) to trade latency for recall.
_CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
ON chunks USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64)
"""

_UPSERT_SQL = """
INSERT INTO chunks (chunk_id, source_type, source_id, section, content, metadata, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (chunk_id) DO UPDATE SET
    content   = EXCLUDED.content,
    metadata  = EXCLUDED.metadata,
    embedding = EXCLUDED.embedding
"""


# ── Public functions ──────────────────────────────────────────────────────────


def create_schema(conn: psycopg.Connection[Any]) -> None:
    """Ensure the chunks table and HNSW index exist (idempotent)."""
    with conn.cursor() as cur:
        cur.execute(_CREATE_TABLE_SQL)
        cur.execute(_CREATE_INDEX_SQL)
    conn.commit()
    log.info("schema_ready")


def embed_texts(
    texts: list[str],
    *,
    voyage_client: VoyageClient,
    model: str = "voyage-3-large",
    batch_size: int = 32,
    input_type: str = "document",
) -> list[list[float]]:
    """Embed *texts* via Voyage AI in batches.

    Args:
        input_type: "document" when indexing, "query" at retrieval time.

    Returns:
        One float vector per input text, in the same order.
    """
    if not texts:
        return []

    all_embeddings: list[list[float]] = []
    total_tokens = 0

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        log.info(
            "embedding_batch",
            start=i,
            end=i + len(batch),
            total=len(texts),
        )
        result = voyage_client.embed(batch, model=model, input_type=input_type)
        all_embeddings.extend(cast(list[list[float]], result.embeddings))
        total_tokens += result.total_tokens

    log.info("embedding_complete", total_tokens=total_tokens, vectors=len(all_embeddings))
    return all_embeddings


# ── Internal helpers ──────────────────────────────────────────────────────────


def _load_chunks(chunks_path: Path) -> list[ProcessedChunk]:
    if not chunks_path.exists():
        log.warning("chunks_file_not_found", path=str(chunks_path))
        return []

    chunks: list[ProcessedChunk] = []
    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            chunks.append(ProcessedChunk.model_validate_json(stripped))

    log.info("chunks_loaded", count=len(chunks), path=str(chunks_path))
    return chunks


def _upsert_all(
    conn: psycopg.Connection[Any],
    chunks: list[ProcessedChunk],
    embeddings: list[list[float]],
) -> int:
    """Bulk-upsert chunks with their embeddings. Returns row count."""
    rows: list[tuple[Any, ...]] = [
        (
            chunk.chunk_id,
            chunk.source_type,
            chunk.source_id,
            chunk.section,
            chunk.content,
            Jsonb(chunk.metadata.model_dump()),
            np.array(embedding, dtype=np.float32),
        )
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]

    with conn.cursor() as cur:
        cur.executemany(_UPSERT_SQL, rows)
    conn.commit()

    log.info("upsert_complete", rows=len(rows))
    return len(rows)


# ── Orchestrator ──────────────────────────────────────────────────────────────


def ingest_chunks(
    chunks_path: Path,
    *,
    db_url: str,
    voyage_api_key: str,
    voyage_model: str = "voyage-3-large",
    embedding_batch_size: int = 32,
    _voyage_client: VoyageClient | None = None,
) -> int:
    """Full ingestion pipeline: load → embed → upsert.

    Args:
        chunks_path: Path to chunks.jsonl produced by the processor.
        db_url: psycopg connection string.
        voyage_api_key: Voyage AI API key.
        voyage_model: Embedding model name.
        embedding_batch_size: Texts per Voyage API call.
        _voyage_client: Injectable Voyage client (used in tests to avoid real API calls).

    Returns:
        Number of chunks upserted.
    """
    chunks = _load_chunks(chunks_path)
    if not chunks:
        log.warning("nothing_to_ingest")
        return 0

    client = _voyage_client or VoyageClient(api_key=voyage_api_key)
    embeddings = embed_texts(
        [c.content for c in chunks],
        voyage_client=client,
        model=voyage_model,
        batch_size=embedding_batch_size,
        input_type="document",
    )

    with psycopg.connect(db_url) as conn:
        register_vector(conn)
        create_schema(conn)
        n = _upsert_all(conn, chunks, embeddings)

    log.info("ingestion_complete", total=n)
    return n


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            structlog.dev.ConsoleRenderer(),
        ]
    )

    def _db_url() -> str:
        host = os.environ.get("POSTGRES_HOST", "localhost")
        port = os.environ.get("POSTGRES_PORT", "5432")
        db = os.environ.get("POSTGRES_DB", "clinical_rag")
        user = os.environ.get("POSTGRES_USER", "rag_user")
        pwd = os.environ.get("POSTGRES_PASSWORD", "changeme")
        return f"postgresql://{user}:{pwd}@{host}:{port}/{db}"

    voyage_key = os.environ.get("VOYAGE_API_KEY", "")
    if not voyage_key:
        raise SystemExit("VOYAGE_API_KEY is not set")

    n = ingest_chunks(
        chunks_path=Path("data/processed/chunks.jsonl"),
        db_url=_db_url(),
        voyage_api_key=voyage_key,
    )
    print(f"\nDone. Upserted {n} chunks.")
