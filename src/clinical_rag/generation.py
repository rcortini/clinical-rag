"""Generation module: synthesise a structured answer from retrieved chunks.

Calls Claude claude-sonnet-4-5 using the tool-use API to guarantee structured output.
The model is forced to call the `submit_rag_answer` tool (schema = GeneratedAnswer),
so the response is always valid JSON — no text-parsing or markdown-fence stripping
needed.  See https://docs.anthropic.com/en/docs/tool-use for details on forced tools.

Abstention: when no chunk meets the min_score threshold, or when the model
populates abstain=True because the evidence is insufficient to answer safely.
"""

from __future__ import annotations

from typing import Any

import structlog
from anthropic import Anthropic
from anthropic.types import Message, ToolUseBlock

from clinical_rag.models import GeneratedAnswer, RetrievedChunk

log: structlog.stdlib.BoundLogger = structlog.get_logger(__name__)

_DEFAULT_MODEL = "claude-sonnet-4-5"
_DEFAULT_MAX_TOKENS = 2048
_MIN_SCORE_THRESHOLD = 0.3  # chunks below this are excluded from context

_TOOL_NAME = "submit_rag_answer"

_SYSTEM_PROMPT = """\
You are a medical evidence synthesis assistant for atopic dermatitis (AD) \
biologics and JAK inhibitors. You help Medical Affairs & Pharmacovigilance teams \
interpret clinical trial and PubMed evidence.

You will be given a clinical question and a set of retrieved evidence chunks. \
Synthesise a concise, factual answer grounded exclusively in the provided chunks. \
Do not add information not present in the chunks.

Use the submit_rag_answer tool to provide your structured response with citations.

Guidelines:
- Set abstain=true when the chunks do not contain enough information to answer safely.
- confidence="high": multiple concordant RCT-level sources; "medium": single study or
  observational data; "low": indirect evidence or heterogeneous results.
- caveats should note limitations: small sample size, indirect comparisons, off-label
  populations, etc.
- Citations must reference actual chunk content — no hallucinated sources.
- Keep each excerpt to ≤ 200 characters verbatim from the chunk text.
"""


def _build_context(chunks: list[RetrievedChunk], min_score: float) -> str:
    """Format chunks into a numbered context block for the prompt."""
    eligible = [c for c in chunks if c.score >= min_score]
    if not eligible:
        return "(No sufficiently relevant evidence chunks found.)"

    parts: list[str] = []
    for i, chunk in enumerate(eligible, 1):
        meta = chunk.metadata
        source_label = (
            f"ClinicalTrials {chunk.source_id} — {meta.title}"
            if chunk.source_type == "clinicaltrials"
            else f"PubMed {chunk.source_id} — {meta.title}"
        )
        section = f" [{chunk.section}]" if chunk.section else ""
        parts.append(
            f"[{i}] {source_label}{section}\n"
            f"Score: {chunk.score:.3f}\n"
            f"{chunk.content}"
        )
    return "\n\n---\n\n".join(parts)


def _extract_answer(response: Message) -> GeneratedAnswer:
    """Extract and validate GeneratedAnswer from the tool_use block in *response*.

    With tool_choice={"type": "tool", "name": _TOOL_NAME} the model is required
    to call the tool, so a missing ToolUseBlock should be impossible in practice.
    We handle it defensively anyway and abstain with a clear caveat.
    """
    tool_block = next(
        (b for b in response.content if isinstance(b, ToolUseBlock)), None
    )
    if tool_block is None:
        log.warning("no_tool_use_block", stop_reason=response.stop_reason)
        return GeneratedAnswer(
            answer="",
            confidence="low",
            caveats=["Model did not return structured output."],
            abstain=True,
        )

    data: dict[str, Any] = tool_block.input
    try:
        return GeneratedAnswer.model_validate(data)
    except Exception as exc:
        log.warning("generation_validate_error", error=str(exc))
        return GeneratedAnswer(
            answer="",
            confidence="low",
            caveats=["Model returned invalid structured output."],
            abstain=True,
        )


# ── Public API ────────────────────────────────────────────────────────────────


def generate(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    anthropic_api_key: str,
    model: str = _DEFAULT_MODEL,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    min_score: float = _MIN_SCORE_THRESHOLD,
    _client: Anthropic | None = None,
) -> GeneratedAnswer:
    """Generate a structured answer from *chunks* for *query*.

    Args:
        query: The clinical question to answer.
        chunks: Retrieved evidence chunks (pre-filtered by retrieval module).
        anthropic_api_key: Anthropic API key (ignored when _client is supplied).
        model: Claude model ID.
        max_tokens: Maximum tokens for the model response.
        min_score: Chunks with score < min_score are excluded from context.
        _client: Injectable Anthropic client (avoids real API calls in tests).

    Returns:
        A GeneratedAnswer with answer, citations, confidence, caveats, abstain.
    """
    client = _client or Anthropic(api_key=anthropic_api_key)

    context = _build_context(chunks, min_score=min_score)
    user_message = f"Question: {query}\n\nEvidence chunks:\n\n{context}"

    log.info(
        "generation_start",
        model=model,
        chunks_total=len(chunks),
        chunks_eligible=len([c for c in chunks if c.score >= min_score]),
    )

    response: Message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=_SYSTEM_PROMPT,
        tools=[
            {
                "name": _TOOL_NAME,
                "description": (
                    "Submit the structured answer with citations to the user's clinical question."
                ),
                "input_schema": GeneratedAnswer.model_json_schema(),
            }
        ],
        tool_choice={"type": "tool", "name": _TOOL_NAME},
        messages=[{"role": "user", "content": user_message}],
    )

    log.info(
        "generation_complete",
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        stop_reason=response.stop_reason,
    )

    answer = _extract_answer(response)
    log.info(
        "generation_parsed",
        abstain=answer.abstain,
        confidence=answer.confidence,
        citations=len(answer.citations),
    )
    return answer


def format_answer(answer: GeneratedAnswer) -> str:
    """Render a GeneratedAnswer as human-readable text for CLI output."""
    if answer.abstain:
        lines = ["[ABSTAIN] Insufficient evidence to answer safely."]
        if answer.caveats:
            lines.append("\nReasons:")
            lines.extend(f"  • {c}" for c in answer.caveats)
        return "\n".join(lines)

    lines = [answer.answer]

    if answer.citations:
        lines.append("\nSources:")
        for i, cit in enumerate(answer.citations, 1):
            lines.append(f"  [{i}] {cit.source_type.upper()} {cit.source_id}: {cit.title}")
            lines.append(f"       \"{cit.excerpt}\"")
            lines.append(f"       → {cit.relevance}")

    lines.append(f"\nConfidence: {answer.confidence.upper()}")

    if answer.caveats:
        lines.append("\nCaveats:")
        lines.extend(f"  • {c}" for c in answer.caveats)

    return "\n".join(lines)
