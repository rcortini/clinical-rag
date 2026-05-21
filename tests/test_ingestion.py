"""Tests for ingestion.py.

Voyage AI and psycopg are mocked throughout — no real API calls or DB connections.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest

from clinical_rag.ingestion import (
    _load_chunks,
    _upsert_all,
    create_schema,
    embed_texts,
    ingest_chunks,
)
from clinical_rag.models import ChunkMetadata, ProcessedChunk

# ── Shared test data ──────────────────────────────────────────────────────────

_DIM = 1024


def _fake_embedding(seed: float = 0.1) -> list[float]:
    return [seed] * _DIM


def _make_chunk(chunk_id: str = "PMID:12345", section: str | None = None) -> ProcessedChunk:
    return ProcessedChunk(
        chunk_id=chunk_id,
        source_type="pubmed",
        source_id="12345",
        section=section,
        content="Dupilumab is an IL-4/IL-13 receptor antagonist for atopic dermatitis.",
        metadata=ChunkMetadata(
            source_type="pubmed",
            source_id="12345",
            title="Dupilumab review",
            journal="NEJM",
            year="2022",
            authors=["Smith J"],
        ),
    )


def _write_chunks_jsonl(path: Path, chunks: list[ProcessedChunk]) -> None:
    path.write_text(
        "\n".join(c.model_dump_json() for c in chunks),
        encoding="utf-8",
    )


# ── embed_texts ───────────────────────────────────────────────────────────────


class TestEmbedTexts:
    def _mock_client(self, embeddings_per_call: list[list[list[float]]]) -> MagicMock:
        client = MagicMock()
        client.embed.side_effect = [
            MagicMock(embeddings=embs, total_tokens=len(embs) * 10)
            for embs in embeddings_per_call
        ]
        return client

    def test_single_batch(self) -> None:
        texts = ["a", "b"]
        expected = [_fake_embedding(0.1), _fake_embedding(0.2)]
        client = self._mock_client([expected])

        result = embed_texts(texts, voyage_client=client, batch_size=32)

        assert result == expected
        client.embed.assert_called_once_with(texts, model="voyage-3-large", input_type="document")

    def test_multiple_batches(self) -> None:
        texts = [f"text {i}" for i in range(5)]
        batch1 = [_fake_embedding(0.1), _fake_embedding(0.2), _fake_embedding(0.3)]
        batch2 = [_fake_embedding(0.4), _fake_embedding(0.5)]
        client = self._mock_client([batch1, batch2])

        result = embed_texts(texts, voyage_client=client, batch_size=3)

        assert len(result) == 5
        assert result[:3] == batch1
        assert result[3:] == batch2
        assert client.embed.call_count == 2
        assert client.embed.call_args_list[0] == call(
            texts[:3], model="voyage-3-large", input_type="document"
        )
        assert client.embed.call_args_list[1] == call(
            texts[3:], model="voyage-3-large", input_type="document"
        )

    def test_empty_input_returns_empty(self) -> None:
        client = MagicMock()
        result = embed_texts([], voyage_client=client)
        assert result == []
        client.embed.assert_not_called()

    def test_custom_model_and_input_type(self) -> None:
        client = self._mock_client([[_fake_embedding()]])
        embed_texts(["q"], voyage_client=client, model="voyage-3", input_type="query")
        client.embed.assert_called_once_with(["q"], model="voyage-3", input_type="query")

    def test_returns_one_vector_per_text(self) -> None:
        n = 7
        texts = [f"t{i}" for i in range(n)]
        client = self._mock_client([[_fake_embedding(i * 0.01) for i in range(n)]])
        result = embed_texts(texts, voyage_client=client, batch_size=100)
        assert len(result) == n


# ── create_schema ─────────────────────────────────────────────────────────────


class TestCreateSchema:
    def test_executes_create_table_and_index(self) -> None:
        mock_conn = MagicMock()
        mock_cur = mock_conn.cursor.return_value.__enter__.return_value

        create_schema(mock_conn)

        assert mock_cur.execute.call_count == 2
        sql_calls = [str(c.args[0]) for c in mock_cur.execute.call_args_list]
        assert any("CREATE TABLE" in s for s in sql_calls)
        assert any("CREATE INDEX" in s for s in sql_calls)
        mock_conn.commit.assert_called_once()


# ── _load_chunks ──────────────────────────────────────────────────────────────


class TestLoadChunks:
    def test_loads_valid_jsonl(self, tmp_path: Path) -> None:
        chunks = [_make_chunk("PMID:1"), _make_chunk("PMID:2")]
        jsonl = tmp_path / "chunks.jsonl"
        _write_chunks_jsonl(jsonl, chunks)

        result = _load_chunks(jsonl)

        assert len(result) == 2
        assert result[0].chunk_id == "PMID:1"
        assert result[1].chunk_id == "PMID:2"

    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        result = _load_chunks(tmp_path / "nonexistent.jsonl")
        assert result == []

    def test_skips_blank_lines(self, tmp_path: Path) -> None:
        chunk = _make_chunk()
        jsonl = tmp_path / "chunks.jsonl"
        jsonl.write_text(
            "\n" + chunk.model_dump_json() + "\n\n",
            encoding="utf-8",
        )
        result = _load_chunks(jsonl)
        assert len(result) == 1

    def test_returns_processed_chunk_instances(self, tmp_path: Path) -> None:
        jsonl = tmp_path / "c.jsonl"
        _write_chunks_jsonl(jsonl, [_make_chunk()])
        result = _load_chunks(jsonl)
        assert isinstance(result[0], ProcessedChunk)


# ── _upsert_all ───────────────────────────────────────────────────────────────


class TestUpsertAll:
    def _mock_conn(self) -> tuple[MagicMock, MagicMock]:
        conn = MagicMock()
        cur = conn.cursor.return_value.__enter__.return_value
        return conn, cur

    def test_calls_executemany_with_correct_row_count(self) -> None:
        conn, cur = self._mock_conn()
        chunks = [_make_chunk(f"PMID:{i}") for i in range(3)]
        embeddings = [_fake_embedding(i * 0.1) for i in range(3)]

        n = _upsert_all(conn, chunks, embeddings)

        assert n == 3
        cur.executemany.assert_called_once()
        rows_arg = cur.executemany.call_args[0][1]
        assert len(rows_arg) == 3

    def test_row_fields_in_correct_order(self) -> None:
        conn, cur = self._mock_conn()
        chunk = _make_chunk("NCT01234#eligibility", section="eligibility")
        chunk = ProcessedChunk(
            chunk_id="NCT01234#eligibility",
            source_type="clinicaltrials",
            source_id="NCT01234",
            section="eligibility",
            content="Adults ≥18 years",
            metadata=ChunkMetadata(
                source_type="clinicaltrials",
                source_id="NCT01234",
                title="A Study",
                phase="PHASE3",
                status="COMPLETED",
            ),
        )
        embedding = _fake_embedding()

        _upsert_all(conn, [chunk], [embedding])

        row: tuple[Any, ...] = cur.executemany.call_args[0][1][0]
        assert row[0] == "NCT01234#eligibility"   # chunk_id
        assert row[1] == "clinicaltrials"          # source_type
        assert row[2] == "NCT01234"                # source_id
        assert row[3] == "eligibility"             # section
        assert "Adults" in row[4]                  # content

    def test_commits_connection(self) -> None:
        conn, _ = self._mock_conn()
        _upsert_all(conn, [_make_chunk()], [_fake_embedding()])
        conn.commit.assert_called_once()

    def test_mismatched_lengths_raise(self) -> None:
        conn, _ = self._mock_conn()
        with pytest.raises(ValueError):
            _upsert_all(conn, [_make_chunk(), _make_chunk("X")], [_fake_embedding()])


# ── ingest_chunks (end-to-end) ────────────────────────────────────────────────


class TestIngestChunks:
    def _setup(
        self,
        tmp_path: Path,
        chunks: list[ProcessedChunk] | None = None,
    ) -> tuple[Path, MagicMock]:
        """Write a JSONL file and return (path, mock_voyage_client)."""
        if chunks is None:
            chunks = [_make_chunk()]
        jsonl = tmp_path / "chunks.jsonl"
        _write_chunks_jsonl(jsonl, chunks)

        mock_voyage = MagicMock()
        mock_voyage.embed.return_value = MagicMock(
            embeddings=[_fake_embedding(i * 0.1) for i in range(len(chunks))],
            total_tokens=len(chunks) * 10,
        )
        return jsonl, mock_voyage

    def test_full_pipeline_returns_count(self, tmp_path: Path) -> None:
        chunks = [_make_chunk(f"PMID:{i}") for i in range(3)]
        jsonl, mock_voyage = self._setup(tmp_path, chunks)
        mock_voyage.embed.return_value.embeddings = [_fake_embedding(i * 0.1) for i in range(3)]
        mock_conn = MagicMock()

        with (
            patch("clinical_rag.ingestion.psycopg.connect") as mock_connect,
            patch("clinical_rag.ingestion.register_vector"),
        ):
            mock_connect.return_value.__enter__.return_value = mock_conn

            n = ingest_chunks(
                jsonl,
                db_url="postgresql://u:p@localhost/db",
                voyage_api_key="key",
                _voyage_client=mock_voyage,
            )

        assert n == 3

    def test_voyage_called_with_document_input_type(self, tmp_path: Path) -> None:
        jsonl, mock_voyage = self._setup(tmp_path)
        mock_conn = MagicMock()

        with (
            patch("clinical_rag.ingestion.psycopg.connect") as mock_connect,
            patch("clinical_rag.ingestion.register_vector"),
        ):
            mock_connect.return_value.__enter__.return_value = mock_conn
            ingest_chunks(
                jsonl,
                db_url="postgresql://u:p@localhost/db",
                voyage_api_key="key",
                _voyage_client=mock_voyage,
            )

        _, kwargs = mock_voyage.embed.call_args
        assert kwargs.get("input_type") == "document"

    def test_schema_created_before_upsert(self, tmp_path: Path) -> None:
        jsonl, mock_voyage = self._setup(tmp_path)
        mock_conn = MagicMock()
        mock_cur = mock_conn.cursor.return_value.__enter__.return_value
        call_order: list[str] = []
        mock_cur.execute.side_effect = lambda *a, **kw: call_order.append("ddl")
        mock_cur.executemany.side_effect = lambda *a, **kw: call_order.append("dml")

        with (
            patch("clinical_rag.ingestion.psycopg.connect") as mock_connect,
            patch("clinical_rag.ingestion.register_vector"),
        ):
            mock_connect.return_value.__enter__.return_value = mock_conn
            ingest_chunks(
                jsonl,
                db_url="postgresql://u:p@localhost/db",
                voyage_api_key="key",
                _voyage_client=mock_voyage,
            )

        assert call_order.index("ddl") < call_order.index("dml")

    def test_empty_jsonl_returns_zero(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        mock_voyage = MagicMock()

        n = ingest_chunks(
            empty,
            db_url="postgresql://u:p@localhost/db",
            voyage_api_key="key",
            _voyage_client=mock_voyage,
        )

        assert n == 0
        mock_voyage.embed.assert_not_called()

    def test_missing_file_returns_zero(self, tmp_path: Path) -> None:
        mock_voyage = MagicMock()

        n = ingest_chunks(
            tmp_path / "nonexistent.jsonl",
            db_url="postgresql://u:p@localhost/db",
            voyage_api_key="key",
            _voyage_client=mock_voyage,
        )

        assert n == 0
