"""Tests for generation.py.

All tests use an injectable Anthropic client mock — no real API calls.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

from clinical_rag.generation import (
    _TOOL_NAME,
    _build_context,
    _extract_answer,
    format_answer,
    generate,
)
from clinical_rag.models import (
    ChunkMetadata,
    Citation,
    GeneratedAnswer,
    RetrievedChunk,
)

# ── Shared helpers ────────────────────────────────────────────────────────────


def _make_chunk(
    chunk_id: str = "PMID:12345",
    source_type: str = "pubmed",
    score: float = 0.85,
    content: str = "Dupilumab reduced EASI-75 in 62% of patients vs 12% placebo.",
    year: str = "2022",
    title: str = "Dupilumab Phase 3 Trial",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_type=source_type,  # type: ignore[arg-type]
        source_id=chunk_id.split(":")[-1] if ":" in chunk_id else chunk_id.lstrip("NCT"),
        section=None,
        content=content,
        score=score,
        metadata=ChunkMetadata(
            source_type=source_type,  # type: ignore[arg-type]
            source_id=chunk_id.split(":")[-1] if ":" in chunk_id else chunk_id,
            title=title,
            year=year,
            authors=[],
        ),
    )


def _mock_tool_use_block(response_data: dict[str, Any]) -> Any:
    """Return a real ToolUseBlock so isinstance checks in _extract_answer work."""
    from anthropic.types import ToolUseBlock

    return ToolUseBlock(id="test_id", input=response_data, name=_TOOL_NAME, type="tool_use")


def _mock_anthropic(response_data: dict[str, Any]) -> MagicMock:
    """Return a mock Anthropic client that yields *response_data* via a tool_use block."""
    client = MagicMock()
    message = MagicMock()
    message.content = [_mock_tool_use_block(response_data)]
    message.usage = MagicMock(input_tokens=100, output_tokens=200)
    message.stop_reason = "tool_use"
    client.messages.create.return_value = message
    return client


def _valid_answer_data(
    answer: str = "Dupilumab is effective.",
    confidence: str = "high",
    abstain: bool = False,
) -> dict[str, Any]:
    return {
        "answer": answer,
        "citations": [
            {
                "source_id": "12345",
                "source_type": "pubmed",
                "title": "Dupilumab Phase 3 Trial",
                "excerpt": "EASI-75 in 62% of patients",
                "relevance": "Demonstrates efficacy vs placebo.",
            }
        ],
        "confidence": confidence,
        "caveats": [],
        "abstain": abstain,
    }


# ── _build_context ─────────────────────────────────────────────────────────────


class TestBuildContext:
    def test_eligible_chunks_appear_in_context(self) -> None:
        chunk = _make_chunk(score=0.9)
        ctx = _build_context([chunk], min_score=0.3)
        assert "Dupilumab" in ctx
        assert "12345" in ctx

    def test_low_score_chunks_excluded(self) -> None:
        chunk = _make_chunk(score=0.1)
        ctx = _build_context([chunk], min_score=0.3)
        assert "No sufficiently relevant" in ctx

    def test_multiple_chunks_numbered(self) -> None:
        chunks = [_make_chunk(f"PMID:{i}", score=0.8) for i in range(3)]
        ctx = _build_context(chunks, min_score=0.3)
        assert "[1]" in ctx
        assert "[2]" in ctx
        assert "[3]" in ctx

    def test_empty_chunks_returns_fallback(self) -> None:
        ctx = _build_context([], min_score=0.3)
        assert "No sufficiently relevant" in ctx

    def test_clinicaltrials_chunk_label(self) -> None:
        chunk = _make_chunk(
            chunk_id="NCT04345367",
            source_type="clinicaltrials",
            score=0.8,
        )
        ctx = _build_context([chunk], min_score=0.3)
        assert "ClinicalTrials" in ctx

    def test_pubmed_chunk_label(self) -> None:
        chunk = _make_chunk(score=0.8)
        ctx = _build_context([chunk], min_score=0.3)
        assert "PubMed" in ctx

    def test_score_shown_in_context(self) -> None:
        chunk = _make_chunk(score=0.75)
        ctx = _build_context([chunk], min_score=0.3)
        assert "0.750" in ctx

    def test_section_shown_when_present(self) -> None:
        chunk = RetrievedChunk(
            chunk_id="PMID:99",
            source_type="pubmed",
            source_id="99",
            section="results",
            content="Some result.",
            score=0.8,
            metadata=ChunkMetadata(
                source_type="pubmed",
                source_id="99",
                title="Test",
                authors=[],
            ),
        )
        ctx = _build_context([chunk], min_score=0.3)
        assert "[results]" in ctx


# ── _extract_answer ───────────────────────────────────────────────────────────


class TestExtractAnswer:
    def _make_message(self, blocks: list[MagicMock]) -> MagicMock:
        msg = MagicMock()
        msg.content = blocks
        msg.stop_reason = "tool_use"
        return msg

    def test_valid_tool_block_returns_generated_answer(self) -> None:
        msg = self._make_message([_mock_tool_use_block(_valid_answer_data())])
        result = _extract_answer(msg)
        assert isinstance(result, GeneratedAnswer)
        assert result.answer == "Dupilumab is effective."
        assert result.confidence == "high"

    def test_citations_parsed(self) -> None:
        msg = self._make_message([_mock_tool_use_block(_valid_answer_data())])
        result = _extract_answer(msg)
        assert len(result.citations) == 1
        assert isinstance(result.citations[0], Citation)
        assert result.citations[0].source_id == "12345"

    def test_abstain_true_preserved(self) -> None:
        data = _valid_answer_data(answer="", abstain=True)
        msg = self._make_message([_mock_tool_use_block(data)])
        result = _extract_answer(msg)
        assert result.abstain is True

    def test_empty_caveats_list(self) -> None:
        msg = self._make_message([_mock_tool_use_block(_valid_answer_data())])
        result = _extract_answer(msg)
        assert result.caveats == []

    def test_no_tool_use_block_returns_abstain(self) -> None:
        """Defensive path: response contains no ToolUseBlock (should not happen in practice)."""
        msg = self._make_message([MagicMock()])  # plain MagicMock is not a ToolUseBlock
        msg.stop_reason = "end_turn"
        result = _extract_answer(msg)
        assert result.abstain is True
        assert result.confidence == "low"

    def test_invalid_schema_returns_abstain(self) -> None:
        # Missing required field "confidence"
        bad_data: dict[str, Any] = {"answer": "x", "abstain": False}
        msg = self._make_message([_mock_tool_use_block(bad_data)])
        result = _extract_answer(msg)
        assert result.abstain is True


# ── generate ──────────────────────────────────────────────────────────────────


class TestGenerate:
    def test_returns_generated_answer(self) -> None:
        client = _mock_anthropic(_valid_answer_data())
        result = generate(
            "How effective is dupilumab?",
            [_make_chunk()],
            anthropic_api_key="key",
            _client=client,
        )
        assert isinstance(result, GeneratedAnswer)

    def test_calls_anthropic_messages_create(self) -> None:
        client = _mock_anthropic(_valid_answer_data())
        generate(
            "How effective is dupilumab?",
            [_make_chunk()],
            anthropic_api_key="key",
            _client=client,
        )
        client.messages.create.assert_called_once()

    def test_query_in_user_message(self) -> None:
        client = _mock_anthropic(_valid_answer_data())
        generate(
            "What is the EASI-75 rate?",
            [_make_chunk()],
            anthropic_api_key="key",
            _client=client,
        )
        call_kwargs = client.messages.create.call_args.kwargs
        user_content: str = call_kwargs["messages"][0]["content"]
        assert "EASI-75 rate" in user_content

    def test_model_passed_to_client(self) -> None:
        client = _mock_anthropic(_valid_answer_data())
        generate(
            "q",
            [_make_chunk()],
            anthropic_api_key="key",
            model="claude-opus-4-7",
            _client=client,
        )
        call_kwargs = client.messages.create.call_args.kwargs
        assert call_kwargs["model"] == "claude-opus-4-7"

    def test_tool_choice_forces_submit_tool(self) -> None:
        client = _mock_anthropic(_valid_answer_data())
        generate("q", [_make_chunk()], anthropic_api_key="key", _client=client)
        call_kwargs = client.messages.create.call_args.kwargs
        assert call_kwargs["tool_choice"] == {"type": "tool", "name": _TOOL_NAME}

    def test_tool_definition_present(self) -> None:
        client = _mock_anthropic(_valid_answer_data())
        generate("q", [_make_chunk()], anthropic_api_key="key", _client=client)
        call_kwargs = client.messages.create.call_args.kwargs
        tools: list[dict[str, Any]] = call_kwargs["tools"]
        assert len(tools) == 1
        assert tools[0]["name"] == _TOOL_NAME
        assert "input_schema" in tools[0]

    def test_tool_schema_derived_from_model(self) -> None:
        client = _mock_anthropic(_valid_answer_data())
        generate("q", [_make_chunk()], anthropic_api_key="key", _client=client)
        call_kwargs = client.messages.create.call_args.kwargs
        schema: dict[str, Any] = call_kwargs["tools"][0]["input_schema"]
        # Schema should contain the GeneratedAnswer fields
        assert "properties" in schema
        assert "answer" in schema["properties"]
        assert "citations" in schema["properties"]
        assert "confidence" in schema["properties"]

    def test_low_score_chunks_filtered_from_context(self) -> None:
        client = _mock_anthropic(_valid_answer_data())
        low_chunk = _make_chunk(score=0.05)
        generate(
            "q",
            [low_chunk],
            anthropic_api_key="key",
            min_score=0.3,
            _client=client,
        )
        call_kwargs = client.messages.create.call_args.kwargs
        user_content: str = call_kwargs["messages"][0]["content"]
        assert "No sufficiently relevant" in user_content

    def test_empty_chunks_returns_answer(self) -> None:
        client = _mock_anthropic(
            {"answer": "", "citations": [], "confidence": "low", "caveats": [], "abstain": True}
        )
        result = generate("q", [], anthropic_api_key="key", _client=client)
        assert isinstance(result, GeneratedAnswer)

    def test_no_tool_use_block_returns_abstain(self) -> None:
        """Defensive: if model somehow doesn't call the tool, we abstain."""
        client = MagicMock()
        message = MagicMock()
        message.content = [MagicMock()]  # plain MagicMock is not a ToolUseBlock
        message.usage = MagicMock(input_tokens=10, output_tokens=5)
        message.stop_reason = "end_turn"
        client.messages.create.return_value = message

        result = generate("q", [_make_chunk()], anthropic_api_key="key", _client=client)
        assert result.abstain is True

    def test_max_tokens_passed_to_client(self) -> None:
        client = _mock_anthropic(_valid_answer_data())
        generate(
            "q",
            [_make_chunk()],
            anthropic_api_key="key",
            max_tokens=512,
            _client=client,
        )
        call_kwargs = client.messages.create.call_args.kwargs
        assert call_kwargs["max_tokens"] == 512


# ── format_answer ─────────────────────────────────────────────────────────────


class TestFormatAnswer:
    def _make_answer(
        self,
        abstain: bool = False,
        confidence: str = "high",
        answer: str = "Dupilumab is effective.",
        caveats: list[str] | None = None,
    ) -> GeneratedAnswer:
        citations = (
            []
            if abstain
            else [
                Citation(
                    source_id="12345",
                    source_type="pubmed",
                    title="Dupilumab Phase 3",
                    excerpt="EASI-75 in 62%",
                    relevance="Demonstrates efficacy.",
                )
            ]
        )
        return GeneratedAnswer(
            answer=answer if not abstain else "",
            citations=citations,
            confidence=confidence,  # type: ignore[arg-type]
            caveats=caveats or [],
            abstain=abstain,
        )

    def test_abstain_shows_abstain_header(self) -> None:
        text = format_answer(self._make_answer(abstain=True))
        assert "[ABSTAIN]" in text

    def test_non_abstain_shows_answer(self) -> None:
        text = format_answer(self._make_answer())
        assert "Dupilumab is effective." in text

    def test_citations_appear_in_output(self) -> None:
        text = format_answer(self._make_answer())
        assert "12345" in text
        assert "EASI-75 in 62%" in text

    def test_confidence_shown(self) -> None:
        text = format_answer(self._make_answer(confidence="medium"))
        assert "MEDIUM" in text

    def test_caveats_shown(self) -> None:
        text = format_answer(self._make_answer(caveats=["Small sample size."]))
        assert "Small sample size." in text

    def test_abstain_caveats_shown(self) -> None:
        text = format_answer(self._make_answer(abstain=True, caveats=["No relevant chunks."]))
        assert "No relevant chunks." in text
