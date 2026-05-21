"""Document processor: converts raw JSON into structured chunks.

Input:  data/raw/ct_*.json and data/raw/pubmed_*.json
Output: data/processed/chunks.jsonl  (one JSON object per line)

Chunk ID conventions:
  ClinicalTrials: "{NCT_ID}#{section}"   e.g. "NCT04345367#eligibility"
  PubMed:         "PMID:{pmid}"           e.g. "PMID:35989428"

Each CT study produces up to six chunks (overview, interventions, eligibility,
primary_outcomes, secondary_outcomes, results). Sections with no extractable
content are skipped. PubMed records always produce exactly one chunk.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import structlog

from clinical_rag.models import ChunkMetadata, ProcessedChunk

log: structlog.stdlib.BoundLogger = structlog.get_logger(__name__)


# ── Internal helpers ──────────────────────────────────────────────────────────


def _dig(obj: Any, *keys: str) -> Any:
    """Safely traverse nested dicts; returns None if any key is absent or wrong type."""
    for key in keys:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def _str(val: Any) -> str:
    return str(val).strip() if val is not None else ""


# ── ClinicalTrials section extractors ────────────────────────────────────────
#
# Each extractor receives the full raw study dict and returns a content string
# or None if the section is absent / empty.  The "raw study dict" is the value
# of the "raw" key in the stored envelope (i.e. the CT.gov protocolSection
# parent object that also contains resultsSection).


def _extract_ct_overview(raw_study: dict[str, Any]) -> str | None:
    proto = raw_study.get("protocolSection", {})
    id_mod = proto.get("identificationModule", {})
    status_mod = proto.get("statusModule", {})
    design_mod = proto.get("designModule", {})
    sponsor_mod = proto.get("sponsorCollaboratorsModule", {})
    desc_mod = proto.get("descriptionModule", {})

    nct_id = _str(id_mod.get("nctId"))
    title = _str(id_mod.get("officialTitle") or id_mod.get("briefTitle"))
    status = _str(status_mod.get("overallStatus"))
    phases = design_mod.get("phases") or []
    phase = ", ".join(_str(p) for p in phases) if phases else "Not specified"
    sponsor = _str(_dig(sponsor_mod, "leadSponsor", "name"))
    enrollment = _str(_dig(design_mod, "enrollmentInfo", "count"))
    start = _str(_dig(status_mod, "startDateStruct", "date"))
    completion = _str(
        _dig(status_mod, "primaryCompletionDateStruct", "date")
        or _dig(status_mod, "completionDateStruct", "date")
    )
    summary = _str(desc_mod.get("briefSummary"))

    lines = [
        "ClinicalTrials.gov Study Overview",
        f"NCT ID: {nct_id}",
        f"Title: {title}",
        f"Status: {status}",
        f"Phase: {phase}",
        f"Sponsor: {sponsor}",
    ]
    if enrollment:
        lines.append(f"Enrollment: {enrollment} participants")
    if start:
        lines.append(f"Start date: {start}")
    if completion:
        lines.append(f"Primary completion: {completion}")
    if summary:
        lines.append(f"\nBrief summary:\n{summary}")

    return "\n".join(lines) if nct_id else None


def _extract_ct_interventions(raw_study: dict[str, Any]) -> str | None:
    proto = raw_study.get("protocolSection", {})
    arms_mod = proto.get("armsInterventionsModule", {})
    interventions: list[dict[str, Any]] = arms_mod.get("interventions", [])

    if not interventions:
        return None

    parts: list[str] = ["Interventions:"]
    for iv in interventions:
        name = _str(iv.get("name"))
        iv_type = _str(iv.get("type"))
        desc = _str(iv.get("description"))
        header = f"\n{name} ({iv_type})" if iv_type else f"\n{name}"
        parts.append(header)
        if desc:
            parts.append(f"  {desc}")

    return "\n".join(parts) if len(parts) > 1 else None


def _extract_ct_eligibility(raw_study: dict[str, Any]) -> str | None:
    proto = raw_study.get("protocolSection", {})
    elig_mod = proto.get("eligibilityModule", {})

    criteria = _str(elig_mod.get("eligibilityCriteria"))
    if not criteria:
        return None

    min_age = _str(elig_mod.get("minimumAge"))
    max_age = _str(elig_mod.get("maximumAge"))
    sex = _str(elig_mod.get("sex"))

    lines = ["Eligibility Criteria:"]
    if min_age or max_age or sex:
        age_str = f"{min_age or 'any'} to {max_age or 'any'}"
        lines.append(f"Age range: {age_str}  |  Sex: {sex or 'All'}\n")
    lines.append(criteria)

    return "\n".join(lines)


def _extract_ct_primary_outcomes(raw_study: dict[str, Any]) -> str | None:
    proto = raw_study.get("protocolSection", {})
    outcomes: list[dict[str, Any]] = _dig(proto, "outcomesModule", "primaryOutcomes") or []

    if not outcomes:
        return None

    parts = ["Primary Outcome Measures:"]
    for i, outcome in enumerate(outcomes, 1):
        measure = _str(outcome.get("measure"))
        description = _str(outcome.get("description"))
        time_frame = _str(outcome.get("timeFrame"))
        parts.append(f"\n{i}. {measure}")
        if description:
            parts.append(f"   Description: {description}")
        if time_frame:
            parts.append(f"   Time frame: {time_frame}")

    return "\n".join(parts) if len(parts) > 1 else None


def _extract_ct_secondary_outcomes(raw_study: dict[str, Any]) -> str | None:
    proto = raw_study.get("protocolSection", {})
    outcomes: list[dict[str, Any]] = _dig(proto, "outcomesModule", "secondaryOutcomes") or []

    if not outcomes:
        return None

    parts = ["Secondary Outcome Measures:"]
    for i, outcome in enumerate(outcomes, 1):
        measure = _str(outcome.get("measure"))
        time_frame = _str(outcome.get("timeFrame"))
        parts.append(f"\n{i}. {measure}")
        if time_frame:
            parts.append(f"   Time frame: {time_frame}")

    return "\n".join(parts) if len(parts) > 1 else None


def _extract_ct_results(raw_study: dict[str, Any]) -> str | None:
    results = raw_study.get("resultsSection")
    if not results:
        return None

    lines = ["Study results are available in the ClinicalTrials.gov record."]

    # Participant flow summary
    flow = results.get("participantFlowModule", {})
    groups: list[dict[str, Any]] = flow.get("groups", [])
    if groups:
        lines.append("\nTreatment arms: " + ", ".join(_str(g.get("title")) for g in groups))

    # Primary outcome result values (best-effort extraction)
    measures: list[dict[str, Any]] = (
        _dig(results, "outcomeMeasuresModule", "outcomeMeasures") or []
    )
    primary = [m for m in measures if _str(m.get("type")) == "PRIMARY"]
    if primary:
        lines.append("\nPrimary outcome results:")
        for m in primary:
            title = _str(m.get("title"))
            if not title:
                continue
            lines.append(f"\n  Outcome: {title}")
            # Walk groups → classes → categories → measurements
            arm_groups: list[dict[str, Any]] = m.get("groups", [])
            group_names = {_str(g.get("id")): _str(g.get("title")) for g in arm_groups}
            classes: list[dict[str, Any]] = m.get("classes", [])
            for cls in classes[:1]:
                for cat in (cls.get("categories") or [])[:1]:
                    for meas in cat.get("measurements") or []:
                        gid = _str(meas.get("groupId"))
                        val = _str(meas.get("value"))
                        gname = group_names.get(gid, gid)
                        if val:
                            lines.append(f"    {gname}: {val}")

    return "\n".join(lines)


# Registry: section name → extractor function
_CT_SECTIONS: dict[str, Callable[[dict[str, Any]], str | None]] = {
    "overview": _extract_ct_overview,
    "interventions": _extract_ct_interventions,
    "eligibility": _extract_ct_eligibility,
    "primary_outcomes": _extract_ct_primary_outcomes,
    "secondary_outcomes": _extract_ct_secondary_outcomes,
    "results": _extract_ct_results,
}


# ── Per-document processors ───────────────────────────────────────────────────


def _ct_metadata(raw_study: dict[str, Any], section: str) -> ChunkMetadata:
    proto = raw_study.get("protocolSection", {})
    id_mod = proto.get("identificationModule", {})
    status_mod = proto.get("statusModule", {})
    design_mod = proto.get("designModule", {})
    sponsor_mod = proto.get("sponsorCollaboratorsModule", {})

    nct_id = _str(id_mod.get("nctId"))
    title = _str(id_mod.get("officialTitle") or id_mod.get("briefTitle"))
    status = _str(status_mod.get("overallStatus")) or None
    phases = design_mod.get("phases") or []
    phase = ", ".join(_str(p) for p in phases) if phases else None
    sponsor_name = _str(_dig(sponsor_mod, "leadSponsor", "name")) or None
    completion = _str(
        _dig(status_mod, "primaryCompletionDateStruct", "date")
        or _dig(status_mod, "completionDateStruct", "date")
    ) or None

    return ChunkMetadata(
        source_type="clinicaltrials",
        source_id=nct_id,
        title=title,
        section=section,
        phase=phase,
        status=status,
        sponsor=sponsor_name,
        completion_date=completion,
    )


def process_ct_study(raw_study: dict[str, Any]) -> list[ProcessedChunk]:
    """Convert a single CT.gov study dict into section chunks."""
    proto = raw_study.get("protocolSection", {})
    nct_id = _str(_dig(proto, "identificationModule", "nctId"))
    if not nct_id:
        log.warning("ct_missing_nct_id")
        return []

    chunks: list[ProcessedChunk] = []
    for section, extractor in _CT_SECTIONS.items():
        content = extractor(raw_study)
        if not content or not content.strip():
            continue
        metadata = _ct_metadata(raw_study, section)
        chunks.append(
            ProcessedChunk(
                chunk_id=f"{nct_id}#{section}",
                source_type="clinicaltrials",
                source_id=nct_id,
                section=section,
                content=content.strip(),
                metadata=metadata,
            )
        )
        log.debug("ct_chunk_created", nct_id=nct_id, section=section)

    return chunks


def process_pubmed_abstract(raw_doc: dict[str, Any]) -> ProcessedChunk | None:
    """Convert a single PubMed raw dict into one chunk."""
    pmid = _str(raw_doc.get("pmid"))
    if not pmid:
        log.warning("pubmed_missing_pmid")
        return None

    title = _str(raw_doc.get("title"))
    abstract = _str(raw_doc.get("abstract"))
    journal = _str(raw_doc.get("journal")) or None
    year = _str(raw_doc.get("year")) or None
    authors: list[str] = raw_doc.get("authors") or []

    # Build a self-contained content string so the embedding carries all context
    lines: list[str] = []
    if title:
        lines.append(f"Title: {title}")
    if authors:
        lines.append(f"Authors: {', '.join(authors[:5])}")  # cap at 5
    if journal and year:
        lines.append(f"Published in: {journal} ({year})")
    elif journal:
        lines.append(f"Published in: {journal}")
    if abstract:
        lines.append(f"\nAbstract:\n{abstract}")

    content = "\n".join(lines)
    if not content.strip():
        log.warning("pubmed_empty_content", pmid=pmid)
        return None

    metadata = ChunkMetadata(
        source_type="pubmed",
        source_id=pmid,
        title=title,
        journal=journal,
        year=year,
        authors=authors,
    )
    return ProcessedChunk(
        chunk_id=f"PMID:{pmid}",
        source_type="pubmed",
        source_id=pmid,
        section=None,
        content=content,
        metadata=metadata,
    )


# ── File-level processor ──────────────────────────────────────────────────────


def process_raw_file(filepath: Path) -> list[ProcessedChunk]:
    """Load one raw JSON file and return its chunks."""
    envelope: dict[str, Any] = json.loads(filepath.read_text(encoding="utf-8"))
    source_type = _str(envelope.get("source_type"))
    raw = envelope.get("raw")

    if not isinstance(raw, dict):
        log.error("invalid_raw_envelope", filepath=str(filepath))
        return []

    if source_type == "clinicaltrials":
        return process_ct_study(raw)
    if source_type == "pubmed":
        chunk = process_pubmed_abstract(raw)
        return [chunk] if chunk else []

    log.warning("unknown_source_type", source_type=source_type, filepath=str(filepath))
    return []


# ── Corpus processor ─────────────────────────────────────────────────────────


def process_corpus(raw_dir: Path, output_path: Path) -> int:
    """Process all raw files and write chunks.jsonl.

    Returns the total number of chunks written.

    The output file is always rewritten from scratch so it stays consistent
    with the current contents of raw_dir.
    """
    raw_files = sorted(raw_dir.glob("*.json"))
    if not raw_files:
        log.warning("no_raw_files", raw_dir=str(raw_dir))
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0

    with output_path.open("w", encoding="utf-8") as fh:
        for filepath in raw_files:
            chunks = process_raw_file(filepath)
            for chunk in chunks:
                fh.write(chunk.model_dump_json() + "\n")
                total += 1
            log.info(
                "file_processed",
                file=filepath.name,
                chunks=len(chunks),
            )

    log.info("corpus_processed", total_chunks=total, output=str(output_path))
    return total


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import structlog
    from dotenv import load_dotenv

    load_dotenv()

    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            structlog.dev.ConsoleRenderer(),
        ]
    )

    n = process_corpus(
        raw_dir=Path("data/raw"),
        output_path=Path("data/processed/chunks.jsonl"),
    )
    print(f"\nDone. Wrote {n} chunks to data/processed/chunks.jsonl")
