"""Shared Pydantic models used across pipeline components."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChunkMetadata(BaseModel):
    """Metadata stored alongside every chunk in the vector store."""

    model_config = {"frozen": True}

    source_type: Literal["clinicaltrials", "pubmed"]
    source_id: str  # NCT ID or PMID
    title: str
    section: str | None = None
    # ClinicalTrials-specific
    phase: str | None = None
    status: str | None = None
    sponsor: str | None = None
    completion_date: str | None = None
    # PubMed-specific
    journal: str | None = None
    year: str | None = None
    authors: list[str] = []


class ProcessedChunk(BaseModel):
    """A single embeddable unit of content with a stable ID."""

    model_config = {"frozen": True}

    chunk_id: str
    source_type: Literal["clinicaltrials", "pubmed"]
    source_id: str
    section: str | None
    content: str
    metadata: ChunkMetadata


class RetrievalFilter(BaseModel):
    """Optional metadata filters applied to the vector similarity search."""

    model_config = {"frozen": True}

    source_type: Literal["clinicaltrials", "pubmed"] | None = None
    year_min: int | None = None
    year_max: int | None = None
    # Substring match against metadata->>'phase', e.g. "PHASE3" or "3"
    phase: str | None = None


class RetrievedChunk(BaseModel):
    """A chunk returned by the retrieval module, with its similarity score."""

    model_config = {"frozen": True}

    chunk_id: str
    source_type: Literal["clinicaltrials", "pubmed"]
    source_id: str
    section: str | None
    content: str
    score: float = Field(ge=0.0, le=1.0)
    metadata: ChunkMetadata


# ── Generation models ─────────────────────────────────────────────────────────


class Citation(BaseModel):
    """A single evidence citation in a generated answer."""

    model_config = {"frozen": True}

    source_id: str  # NCT ID or PMID
    source_type: Literal["clinicaltrials", "pubmed"]
    title: str
    excerpt: str  # verbatim supporting passage from the chunk
    relevance: str  # one sentence explaining why this source supports the answer


class GeneratedAnswer(BaseModel):
    """Structured answer produced by the generation module."""

    model_config = {"frozen": True}

    answer: str  # synthesised narrative response; empty string when abstain=True
    citations: list[Citation] = []
    confidence: Literal["high", "medium", "low"]
    caveats: list[str] = []
    abstain: bool = False  # True when evidence is insufficient to answer safely

    @field_validator("answer")
    @classmethod
    def answer_required_unless_abstain(cls, v: str) -> str:
        return v
