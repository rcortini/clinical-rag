"""Tests for query.py CLI entry point.

All tests mock retrieve() and generate() — no real DB or API calls.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from clinical_rag.models import (
    ChunkMetadata,
    Citation,
    GeneratedAnswer,
    RetrievedChunk,
)
from clinical_rag.query import _build_parser, _source_url, main

# ── Shared helpers ────────────────────────────────────────────────────────────


def _make_chunk(score: float = 0.85) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="PMID:12345",
        source_type="pubmed",
        source_id="12345",
        section=None,
        content="Dupilumab reduced EASI-75 in 62% of patients.",
        score=score,
        metadata=ChunkMetadata(
            source_type="pubmed",
            source_id="12345",
            title="Dupilumab Phase 3",
            year="2022",
            authors=[],
        ),
    )


def _make_answer(
    abstain: bool = False,
    confidence: str = "high",
) -> GeneratedAnswer:
    return GeneratedAnswer(
        answer="" if abstain else "Dupilumab is effective.",
        citations=[]
        if abstain
        else [
            Citation(
                source_id="12345",
                source_type="pubmed",
                title="Dupilumab Phase 3",
                excerpt="EASI-75 in 62%",
                relevance="Demonstrates efficacy.",
            )
        ],
        confidence=confidence,  # type: ignore[arg-type]
        caveats=[],
        abstain=abstain,
    )


# ── _source_url ───────────────────────────────────────────────────────────────


class TestSourceUrl:
    def test_pubmed_url(self) -> None:
        url = _source_url("pubmed", "12345")
        assert "pubmed.ncbi.nlm.nih.gov/12345" in url

    def test_clinicaltrials_url(self) -> None:
        url = _source_url("clinicaltrials", "NCT04345367")
        assert "clinicaltrials.gov/study/NCT04345367" in url


# ── _build_parser ─────────────────────────────────────────────────────────────


class TestBuildParser:
    def test_question_required(self) -> None:
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])

    def test_question_parsed(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["What is dupilumab?"])
        assert args.question == "What is dupilumab?"

    def test_default_top_k(self) -> None:
        args = _build_parser().parse_args(["q"])
        assert args.top_k == 10

    def test_top_k_override(self) -> None:
        args = _build_parser().parse_args(["q", "--top-k", "5"])
        assert args.top_k == 5

    def test_rerank_default_false(self) -> None:
        args = _build_parser().parse_args(["q"])
        assert args.rerank is False

    def test_rerank_flag(self) -> None:
        args = _build_parser().parse_args(["q", "--rerank"])
        assert args.rerank is True

    def test_source_type_filter(self) -> None:
        args = _build_parser().parse_args(["q", "--source-type", "pubmed"])
        assert args.source_type == "pubmed"

    def test_year_filters(self) -> None:
        args = _build_parser().parse_args(["q", "--year-min", "2020", "--year-max", "2024"])
        assert args.year_min == 2020
        assert args.year_max == 2024

    def test_phase_filter(self) -> None:
        args = _build_parser().parse_args(["q", "--phase", "PHASE3"])
        assert args.phase == "PHASE3"

    def test_invalid_source_type_exits(self) -> None:
        with pytest.raises(SystemExit):
            _build_parser().parse_args(["q", "--source-type", "unknown"])


# ── main ──────────────────────────────────────────────────────────────────────

_ENV = {
    "ANTHROPIC_API_KEY": "test-anthropic-key",
    "VOYAGE_API_KEY": "test-voyage-key",
}


class TestMain:
    def _run(
        self,
        argv: list[str],
        chunks: list[RetrievedChunk] | None = None,
        answer: GeneratedAnswer | None = None,
        env: dict[str, str] | None = None,
    ) -> tuple[int, str]:
        """Run main() with mocked retrieve/generate; return (exit_code, stdout)."""
        if chunks is None:
            chunks = [_make_chunk()]
        if answer is None:
            answer = _make_answer()

        env_vars = {**_ENV, **(env or {})}

        with (
            patch.dict(os.environ, env_vars, clear=False),
            patch("clinical_rag.query.retrieve", return_value=chunks),
            patch("clinical_rag.query.generate", return_value=answer),
            patch("builtins.print") as mock_print,
        ):
            code = main(argv)
            output = "\n".join(str(c.args[0]) for c in mock_print.call_args_list if c.args)
            return code, output

    def test_returns_zero_on_success(self) -> None:
        code, _ = self._run(["What is dupilumab?"])
        assert code == 0

    def test_question_printed(self) -> None:
        _, output = self._run(["What is dupilumab?"])
        assert "What is dupilumab?" in output

    def test_answer_printed(self) -> None:
        _, output = self._run(["q"])
        assert "Dupilumab is effective." in output

    def test_source_urls_printed(self) -> None:
        _, output = self._run(["q"])
        assert "pubmed.ncbi.nlm.nih.gov" in output

    def test_abstain_output(self) -> None:
        _, output = self._run(["q"], answer=_make_answer(abstain=True))
        assert "ABSTAIN" in output

    def test_show_chunks_prints_chunk_content(self) -> None:
        _, output = self._run(["q", "--show-chunks"])
        assert "Retrieved" in output
        assert "Dupilumab reduced" in output

    def test_missing_anthropic_key_exits(self) -> None:
        with (
            patch("clinical_rag.query.load_dotenv"),
            patch.dict(os.environ, {"VOYAGE_API_KEY": "vk"}, clear=True),
            patch("clinical_rag.query.retrieve"),
            patch("clinical_rag.query.generate"),
            pytest.raises(SystemExit),
        ):
            main(["q"])

    def test_missing_voyage_key_exits(self) -> None:
        with (
            patch("clinical_rag.query.load_dotenv"),
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "ak"}, clear=True),
            patch("clinical_rag.query.retrieve"),
            patch("clinical_rag.query.generate"),
            pytest.raises(SystemExit),
        ):
            main(["q"])

    def test_retrieve_called_with_filters(self) -> None:
        with (
            patch.dict(os.environ, _ENV, clear=False),
            patch("clinical_rag.query.retrieve", return_value=[]) as mock_retrieve,
            patch("clinical_rag.query.generate", return_value=_make_answer()),
            patch("builtins.print"),
        ):
            main(["q", "--source-type", "pubmed", "--year-min", "2020"])

        call_kwargs = mock_retrieve.call_args.kwargs
        assert call_kwargs["filters"].source_type == "pubmed"
        assert call_kwargs["filters"].year_min == 2020

    def test_top_k_passed_to_retrieve(self) -> None:
        with (
            patch.dict(os.environ, _ENV, clear=False),
            patch("clinical_rag.query.retrieve", return_value=[]) as mock_retrieve,
            patch("clinical_rag.query.generate", return_value=_make_answer()),
            patch("builtins.print"),
        ):
            main(["q", "--top-k", "7"])

        assert mock_retrieve.call_args.kwargs["top_k"] == 7

    def test_rerank_passed_to_retrieve(self) -> None:
        with (
            patch.dict(os.environ, _ENV, clear=False),
            patch("clinical_rag.query.retrieve", return_value=[]) as mock_retrieve,
            patch("clinical_rag.query.generate", return_value=_make_answer()),
            patch("builtins.print"),
        ):
            main(["q", "--rerank"])

        assert mock_retrieve.call_args.kwargs["rerank"] is True

    def test_model_passed_to_generate(self) -> None:
        with (
            patch.dict(os.environ, _ENV, clear=False),
            patch("clinical_rag.query.retrieve", return_value=[]),
            patch("clinical_rag.query.generate", return_value=_make_answer()) as mock_generate,
            patch("builtins.print"),
        ):
            main(["q", "--model", "claude-opus-4-7"])

        assert mock_generate.call_args.kwargs["model"] == "claude-opus-4-7"
