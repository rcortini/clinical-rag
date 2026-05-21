"""Shared Pydantic models used across pipeline components."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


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
