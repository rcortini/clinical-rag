"""Tests for retrieval.py.

Unit tests (no Docker): _build_where, _rerank_chunks, retrieve with mocked deps.
Integration tests (Docker): retrieve against a real pgvector instance.
  Run with: pytest -m integration
  Skip with: pytest -m "not integration"  (default)
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from clinical_rag.models import ChunkMetadata, RetrievalFilter, RetrievedChunk
from clinical_rag.retrieval import (
    _RERANK_PREFETCH_MULT,
    _build_where,
    _rerank_chunks,
    _run_query,
    retrieve,
)

# ── Shared helpers ────────────────────────────────────────────────────────────

_DIM = 1024


def _fake_vec(seed: float = 0.1) -> list[float]:
    return [seed] * _DIM


def _np_vec(seed: float = 0.1) -> np.ndarray[Any, np.dtype[np.float32]]:
    return np.array(_fake_vec(seed), dtype=np.float32)


def _make_metadata(
    source_type: str = "pubmed",
    year: str = "2022",
    phase: str | None = None,
) -> ChunkMetadata:
    return ChunkMetadata(
        source_type=source_type,  # type: ignore[arg-type]
        source_id="99999",
        title="Test title",
        year=year,
        phase=phase,
    )


def _db_row(
    chunk_id: str = "PMID:99999",
    source_type: str = "pubmed",
    score: float = 0.9,
    year: str = "2022",
) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "source_type": source_type,
        "source_id": chunk_id.split(":")[-1],
        "section": None,
        "content": "Dupilumab reduced EASI scores significantly.",
        "score": score,
        "metadata": {
            "source_type": source_type,
            "source_id": chunk_id.split(":")[-1],
            "title": "Test",
            "section": None,
            "phase": None,
            "status": None,
            "sponsor": None,
            "completion_date": None,
            "journal": "NEJM",
            "year": year,
            "authors": [],
        },
    }


# ── _build_where ──────────────────────────────────────────────────────────────


class TestBuildWhere:
    def test_empty_filter_returns_no_where(self) -> None:
        sql, params = _build_where(RetrievalFilter())
        assert sql == ""
        assert params == []

    def test_source_type_filter(self) -> None:
        sql, params = _build_where(RetrievalFilter(source_type="pubmed"))
        assert "source_type = %s" in sql
        assert params == ["pubmed"]
        assert sql.startswith("WHERE")

    def test_year_min_filter(self) -> None:
        sql, params = _build_where(RetrievalFilter(year_min=2020))
        assert "NULLIF" in sql
        assert ">= %s" in sql
        assert params == [2020]

    def test_year_max_filter(self) -> None:
        sql, params = _build_where(RetrievalFilter(year_max=2023))
        assert "<= %s" in sql
        assert params == [2023]

    def test_year_range_filter(self) -> None:
        sql, params = _build_where(RetrievalFilter(year_min=2020, year_max=2023))
        assert ">= %s" in sql
        assert "<= %s" in sql
        assert params == [2020, 2023]

    def test_phase_filter_uses_ilike(self) -> None:
        sql, params = _build_where(RetrievalFilter(phase="PHASE3"))
        assert "ILIKE" in sql
        assert params == ["%PHASE3%"]

    def test_combined_filters(self) -> None:
        f = RetrievalFilter(source_type="clinicaltrials", year_min=2019, phase="PHASE3")
        sql, params = _build_where(f)
        assert "source_type = %s" in sql
        assert ">= %s" in sql
        assert "ILIKE" in sql
        assert params == ["clinicaltrials", 2019, "%PHASE3%"]

    def test_filter_params_order_matches_sql_placeholders(self) -> None:
        """Number of %s in WHERE must equal len(params)."""
        f = RetrievalFilter(
            source_type="pubmed", year_min=2020, year_max=2024, phase="PHASE2"
        )
        sql, params = _build_where(f)
        assert sql.count("%s") == len(params)


# ── _rerank_chunks ────────────────────────────────────────────────────────────


class TestRerankChunks:
    def _make_chunks(self, n: int) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id=f"PMID:{i}",
                source_type="pubmed",
                source_id=str(i),
                section=None,
                content=f"content {i}",
                score=0.9 - i * 0.05,
                metadata=_make_metadata(),
            )
            for i in range(n)
        ]

    def _mock_voyage(
        self, top_k: int, reordered_indices: list[int]
    ) -> MagicMock:
        """Return a mock that reorders candidates by reordered_indices."""
        client = MagicMock()
        results = [
            MagicMock(index=idx, relevance_score=1.0 - rank * 0.1)
            for rank, idx in enumerate(reordered_indices[:top_k])
        ]
        client.rerank.return_value = MagicMock(results=results, total_tokens=50)
        return client

    def test_returns_top_k(self) -> None:
        chunks = self._make_chunks(6)
        client = self._mock_voyage(top_k=3, reordered_indices=[4, 1, 3, 0, 2, 5])

        result = _rerank_chunks("query", chunks, voyage_client=client, top_k=3)

        assert len(result) == 3

    def test_reorders_by_reranker_score(self) -> None:
        chunks = self._make_chunks(3)
        # Reranker puts chunk 2 first, chunk 0 second, chunk 1 third
        client = self._mock_voyage(top_k=3, reordered_indices=[2, 0, 1])

        result = _rerank_chunks("query", chunks, voyage_client=client, top_k=3)

        assert result[0].chunk_id == "PMID:2"
        assert result[1].chunk_id == "PMID:0"
        assert result[2].chunk_id == "PMID:1"

    def test_score_replaced_by_relevance_score(self) -> None:
        chunks = self._make_chunks(2)
        client = self._mock_voyage(top_k=2, reordered_indices=[0, 1])

        result = _rerank_chunks("query", chunks, voyage_client=client, top_k=2)

        assert result[0].score == pytest.approx(1.0)
        assert result[1].score == pytest.approx(0.9)

    def test_empty_candidates_returns_empty(self) -> None:
        client = MagicMock()
        result = _rerank_chunks("q", [], voyage_client=client, top_k=5)
        assert result == []
        client.rerank.assert_not_called()

    def test_rerank_called_with_correct_args(self) -> None:
        chunks = self._make_chunks(3)
        client = self._mock_voyage(top_k=2, reordered_indices=[1, 2])

        _rerank_chunks("my query", chunks, voyage_client=client, top_k=2)

        client.rerank.assert_called_once_with(
            query="my query",
            documents=["content 0", "content 1", "content 2"],
            model="voyage-rerank-2.5",
            top_k=2,
        )


# ── _run_query (mocked DB) ────────────────────────────────────────────────────


class TestRunQuery:
    def _mock_conn(
        self, rows: list[dict[str, Any]]
    ) -> tuple[MagicMock, MagicMock]:
        conn = MagicMock()
        cur = conn.cursor.return_value.__enter__.return_value
        cur.fetchall.return_value = rows
        return conn, cur

    def test_returns_retrieved_chunks(self) -> None:
        conn, _ = self._mock_conn([_db_row()])
        result = _run_query(conn, _np_vec(), RetrievalFilter(), top_k=10, ef_search=100)
        assert len(result) == 1
        assert isinstance(result[0], RetrievedChunk)

    def test_sets_ef_search_before_main_query(self) -> None:
        conn, cur = self._mock_conn([])
        _run_query(conn, _np_vec(), RetrievalFilter(), top_k=5, ef_search=80)

        calls = [str(c.args[0]) for c in cur.execute.call_args_list]
        # First call should be SET hnsw.ef_search
        assert "ef_search" in calls[0]
        # Second call is the SELECT
        assert "SELECT" in calls[1]

    def test_chunk_score_mapped_correctly(self) -> None:
        conn, _ = self._mock_conn([_db_row(score=0.87)])
        result = _run_query(conn, _np_vec(), RetrievalFilter(), top_k=1, ef_search=100)
        assert result[0].score == pytest.approx(0.87)

    def test_filter_params_passed_to_execute(self) -> None:
        conn, cur = self._mock_conn([])
        filters = RetrievalFilter(source_type="pubmed")
        _run_query(conn, _np_vec(), filters, top_k=5, ef_search=100)

        main_call = cur.execute.call_args_list[1]  # second call is SELECT
        params: list[Any] = main_call.args[1]
        # Pull out only scalar params (skip numpy vectors)
        scalar_params = [p for p in params if not isinstance(p, np.ndarray)]
        assert "pubmed" in scalar_params


# ── retrieve (end-to-end, mocked) ─────────────────────────────────────────────


class TestRetrieve:
    def _mock_voyage(
        self, n_results: int = 1, scores: list[float] | None = None
    ) -> MagicMock:
        if scores is None:
            scores = [0.9 - i * 0.05 for i in range(n_results)]
        client = MagicMock()
        client.embed.return_value = MagicMock(
            embeddings=[_fake_vec()],
            total_tokens=10,
        )
        return client

    def _mock_conn_with_rows(
        self, rows: list[dict[str, Any]]
    ) -> MagicMock:
        conn = MagicMock()
        cur = conn.cursor.return_value.__enter__.return_value
        cur.fetchall.return_value = rows
        return conn

    def test_returns_list_of_retrieved_chunks(self) -> None:
        mock_voyage = self._mock_voyage()
        mock_conn = self._mock_conn_with_rows([_db_row()])

        result = retrieve(
            "What is dupilumab?",
            db_url="postgresql://u:p@h/db",
            voyage_api_key="key",
            _voyage_client=mock_voyage,
            _conn=mock_conn,
        )

        assert len(result) == 1
        assert isinstance(result[0], RetrievedChunk)

    def test_query_embedded_with_query_input_type(self) -> None:
        mock_voyage = self._mock_voyage()
        mock_conn = self._mock_conn_with_rows([])

        retrieve(
            "What is dupilumab?",
            db_url="postgresql://u:p@h/db",
            voyage_api_key="key",
            _voyage_client=mock_voyage,
            _conn=mock_conn,
        )

        _, kwargs = mock_voyage.embed.call_args
        assert kwargs.get("input_type") == "query"

    def test_respects_top_k(self) -> None:
        rows = [_db_row(f"PMID:{i}") for i in range(8)]
        mock_voyage = self._mock_voyage()
        mock_conn = self._mock_conn_with_rows(rows)

        result = retrieve(
            "query",
            db_url="postgresql://u:p@h/db",
            voyage_api_key="key",
            top_k=5,
            _voyage_client=mock_voyage,
            _conn=mock_conn,
        )

        assert len(result) <= 5

    def test_no_rerank_by_default(self) -> None:
        mock_voyage = self._mock_voyage()
        mock_conn = self._mock_conn_with_rows([_db_row()])

        retrieve(
            "q",
            db_url="postgresql://u:p@h/db",
            voyage_api_key="key",
            _voyage_client=mock_voyage,
            _conn=mock_conn,
        )

        mock_voyage.rerank.assert_not_called()

    def test_rerank_fetches_multiplied_candidates(self) -> None:
        """When rerank=True, ANN query should request top_k * prefetch_mult rows."""
        top_k = 5
        ann_rows = [_db_row(f"PMID:{i}") for i in range(top_k * _RERANK_PREFETCH_MULT)]
        mock_voyage = self._mock_voyage()
        mock_conn = self._mock_conn_with_rows(ann_rows)
        # Set up mock reranker to return top_k results
        rerank_results = [
            MagicMock(index=i, relevance_score=0.9 - i * 0.05)
            for i in range(top_k)
        ]
        mock_voyage.rerank.return_value = MagicMock(
            results=rerank_results, total_tokens=100
        )

        result = retrieve(
            "q",
            db_url="postgresql://u:p@h/db",
            voyage_api_key="key",
            top_k=top_k,
            rerank=True,
            _voyage_client=mock_voyage,
            _conn=mock_conn,
        )

        # Verify reranker was called with all prefetched candidates
        call_args = mock_voyage.rerank.call_args
        assert len(call_args.kwargs["documents"]) == top_k * _RERANK_PREFETCH_MULT
        assert len(result) == top_k

    def test_rerank_calls_voyage_reranker(self) -> None:
        rows = [_db_row(f"PMID:{i}") for i in range(6)]
        mock_voyage = self._mock_voyage()
        mock_conn = self._mock_conn_with_rows(rows)
        mock_voyage.rerank.return_value = MagicMock(
            results=[MagicMock(index=0, relevance_score=0.95)],
            total_tokens=30,
        )

        retrieve(
            "query",
            db_url="postgresql://u:p@h/db",
            voyage_api_key="key",
            top_k=1,
            rerank=True,
            _voyage_client=mock_voyage,
            _conn=mock_conn,
        )

        mock_voyage.rerank.assert_called_once()

    def test_empty_db_returns_empty_list(self) -> None:
        mock_voyage = self._mock_voyage()
        mock_conn = self._mock_conn_with_rows([])

        result = retrieve(
            "q",
            db_url="postgresql://u:p@h/db",
            voyage_api_key="key",
            _voyage_client=mock_voyage,
            _conn=mock_conn,
        )

        assert result == []

    def test_filter_passed_through(self) -> None:
        mock_voyage = self._mock_voyage()
        mock_conn = self._mock_conn_with_rows([])

        retrieve(
            "q",
            db_url="postgresql://u:p@h/db",
            voyage_api_key="key",
            filters=RetrievalFilter(source_type="clinicaltrials"),
            _voyage_client=mock_voyage,
            _conn=mock_conn,
        )

        # The cursor's main execute call should include "clinicaltrials" in scalar params
        cur = mock_conn.cursor.return_value.__enter__.return_value
        all_params: list[Any] = cur.execute.call_args_list[1].args[1]
        scalar_params = [p for p in all_params if not isinstance(p, np.ndarray)]
        assert "clinicaltrials" in scalar_params


# ── Integration tests (real pgvector via docker-compose) ──────────────────────
#
# Requires: docker compose up -d
# Run with: pytest -m integration
#
# The fixture uses the same DB settings as .env.example defaults.
# It seeds a fresh table (schema is CREATE IF NOT EXISTS) and cleans up after.


def _compose_db_url() -> str:
    import os

    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    db = os.environ.get("POSTGRES_DB", "clinical_rag")
    user = os.environ.get("POSTGRES_USER", "rag_user")
    pwd = os.environ.get("POSTGRES_PASSWORD", "changeme")
    return f"postgresql://{user}:{pwd}@{host}:{port}/{db}"


@pytest.fixture(scope="module")
def seeded_conn() -> Any:
    """Connect to the docker-compose postgres, seed test data, yield connection."""
    import psycopg
    from pgvector.psycopg import register_vector  # type: ignore[import-untyped]

    from clinical_rag.ingestion import _upsert_all, create_schema
    from clinical_rag.models import ChunkMetadata, ProcessedChunk

    url = _compose_db_url()
    try:
        conn = psycopg.connect(url, connect_timeout=3)
    except Exception:
        pytest.skip("pgvector DB not reachable — run: docker compose up -d")

    register_vector(conn)
    create_schema(conn)

    rng = np.random.default_rng(42)
    chunks = [
        ProcessedChunk(
            chunk_id=f"TEST_PMID:{i}",
            source_type="pubmed",
            source_id=str(i),
            section=None,
            content=f"Dupilumab clinical trial result {i}.",
            metadata=ChunkMetadata(
                source_type="pubmed",
                source_id=str(i),
                title=f"Study {i}",
                year=str(2018 + i),
                journal="NEJM",
                authors=[],
            ),
        )
        for i in range(10)
    ]
    embeddings = [rng.random(_DIM).tolist() for _ in chunks]
    _upsert_all(conn, chunks, embeddings)

    yield conn

    # Cleanup seeded rows so the test table stays clean
    conn.rollback()  # clear any error state from failed tests
    with conn.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE chunk_id LIKE 'TEST_PMID:%'")
    conn.commit()
    conn.close()


@pytest.mark.integration
def test_integration_retrieve_returns_results(seeded_conn: Any) -> None:
    """Real HNSW query returns RetrievedChunks with valid scores."""
    from clinical_rag.models import RetrievalFilter

    rng = np.random.default_rng(0)
    query_vec = rng.random(_DIM).astype(np.float32)

    result = _run_query(seeded_conn, query_vec, RetrievalFilter(), top_k=5, ef_search=40)

    assert len(result) == 5
    assert all(isinstance(c, RetrievedChunk) for c in result)
    assert all(0.0 <= c.score <= 1.0 for c in result)


@pytest.mark.integration
def test_integration_source_type_filter(seeded_conn: Any) -> None:
    """source_type filter returns only matching rows."""
    from clinical_rag.models import RetrievalFilter

    rng = np.random.default_rng(1)
    query_vec = rng.random(_DIM).astype(np.float32)

    result = _run_query(
        seeded_conn,
        query_vec,
        RetrievalFilter(source_type="pubmed"),
        top_k=10,
        ef_search=40,
    )
    assert all(c.source_type == "pubmed" for c in result)


@pytest.mark.integration
def test_integration_year_filter(seeded_conn: Any) -> None:
    """year_min filter excludes older records."""
    from clinical_rag.models import RetrievalFilter

    rng = np.random.default_rng(2)
    query_vec = rng.random(_DIM).astype(np.float32)

    result = _run_query(
        seeded_conn,
        query_vec,
        RetrievalFilter(year_min=2022),
        top_k=10,
        ef_search=40,
    )
    # Seeds have years 2018..2027; year_min=2022 should return 6 records (2022-2027)
    assert all(int(c.metadata.year or 0) >= 2022 for c in result)
