"""Tests for processor.py.

Uses real fixture files in tests/fixtures/ — no mocking needed since the
processor is pure data transformation (no network calls).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from clinical_rag.models import ProcessedChunk
from clinical_rag.processor import (
    _extract_ct_eligibility,
    _extract_ct_interventions,
    _extract_ct_overview,
    _extract_ct_primary_outcomes,
    _extract_ct_results,
    _extract_ct_secondary_outcomes,
    process_corpus,
    process_ct_study,
    process_pubmed_abstract,
    process_raw_file,
)

FIXTURES = Path(__file__).parent / "fixtures"
CT_FIXTURE = FIXTURES / "ct_NCT04345367.json"
CT_NO_RESULTS = FIXTURES / "ct_NCT03334396.json"
PUBMED_FIXTURE = FIXTURES / "pubmed_35989428.json"


# ── Helpers ───────────────────────────────────────────────────────────────────


def _load_raw(filepath: Path) -> dict[str, Any]:
    envelope: dict[str, Any] = json.loads(filepath.read_text(encoding="utf-8"))
    raw: dict[str, Any] = envelope["raw"]
    return raw


def _load_fixture(filepath: Path) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(filepath.read_text(encoding="utf-8"))
    return result


# ── Section extractor unit tests ──────────────────────────────────────────────


class TestCTSectionExtractors:
    def setup_method(self) -> None:
        self.raw = _load_raw(CT_FIXTURE)

    def test_overview_contains_key_fields(self) -> None:
        content = _extract_ct_overview(self.raw)
        assert content is not None
        assert "NCT04345367" in content
        assert "PHASE3" in content or "Phase 3" in content
        assert "Regeneron" in content
        assert "708" in content
        assert "brief summary" in content.lower() or "dupilumab" in content.lower()

    def test_interventions_lists_drugs(self) -> None:
        content = _extract_ct_interventions(self.raw)
        assert content is not None
        assert "Dupilumab" in content
        assert "Placebo" in content
        assert "BIOLOGICAL" in content or "Biological" in content

    def test_eligibility_contains_criteria(self) -> None:
        content = _extract_ct_eligibility(self.raw)
        assert content is not None
        assert "Inclusion" in content
        assert "Exclusion" in content
        assert "18 Years" in content

    def test_primary_outcomes_contains_measures(self) -> None:
        content = _extract_ct_primary_outcomes(self.raw)
        assert content is not None
        assert "IGA" in content
        assert "EASI-75" in content
        assert "Week 16" in content

    def test_secondary_outcomes_present(self) -> None:
        content = _extract_ct_secondary_outcomes(self.raw)
        assert content is not None
        assert "NRS" in content

    def test_results_section_extracted(self) -> None:
        content = _extract_ct_results(self.raw)
        assert content is not None
        assert "36.1" in content  # dupilumab arm value
        assert "8.5" in content   # placebo arm value

    def test_results_absent_returns_none(self) -> None:
        raw_no_results = _load_raw(CT_NO_RESULTS)
        content = _extract_ct_results(raw_no_results)
        assert content is None

    def test_secondary_outcomes_empty_skipped(self) -> None:
        raw = _load_raw(CT_NO_RESULTS)
        content = _extract_ct_secondary_outcomes(raw)
        assert content is None

    def test_missing_interventions_returns_none(self) -> None:
        empty_study: dict[str, Any] = {"protocolSection": {"armsInterventionsModule": {}}}
        assert _extract_ct_interventions(empty_study) is None

    def test_missing_eligibility_returns_none(self) -> None:
        empty_study: dict[str, Any] = {"protocolSection": {"eligibilityModule": {}}}
        assert _extract_ct_eligibility(empty_study) is None


# ── CT study → chunks ─────────────────────────────────────────────────────────


class TestProcessCTStudy:
    def setup_method(self) -> None:
        self.raw = _load_raw(CT_FIXTURE)
        self.chunks = process_ct_study(self.raw)

    def test_produces_expected_sections(self) -> None:
        sections = {c.section for c in self.chunks}
        assert "overview" in sections
        assert "interventions" in sections
        assert "eligibility" in sections
        assert "primary_outcomes" in sections
        assert "results" in sections

    def test_chunk_ids_are_stable(self) -> None:
        for chunk in self.chunks:
            assert chunk.chunk_id == f"NCT04345367#{chunk.section}"

    def test_source_type_and_id(self) -> None:
        for chunk in self.chunks:
            assert chunk.source_type == "clinicaltrials"
            assert chunk.source_id == "NCT04345367"

    def test_metadata_fields_populated(self) -> None:
        overview = next(c for c in self.chunks if c.section == "overview")
        assert overview.metadata.phase is not None
        assert "PHASE3" in overview.metadata.phase or "Phase" in overview.metadata.phase
        assert overview.metadata.status == "COMPLETED"
        assert overview.metadata.sponsor is not None
        assert "Regeneron" in overview.metadata.sponsor
        assert overview.metadata.completion_date is not None

    def test_no_empty_content(self) -> None:
        for chunk in self.chunks:
            assert chunk.content.strip() != ""

    def test_missing_nct_id_returns_empty(self) -> None:
        bad: dict[str, Any] = {"protocolSection": {"identificationModule": {}}}
        assert process_ct_study(bad) == []

    def test_study_without_results_skips_results_chunk(self) -> None:
        raw_no_results = _load_raw(CT_NO_RESULTS)
        chunks = process_ct_study(raw_no_results)
        sections = {c.section for c in chunks}
        assert "results" not in sections

    def test_is_pydantic_model(self) -> None:
        for chunk in self.chunks:
            assert isinstance(chunk, ProcessedChunk)


# ── PubMed abstract → chunk ───────────────────────────────────────────────────


class TestProcessPubmedAbstract:
    def setup_method(self) -> None:
        self.raw = _load_raw(PUBMED_FIXTURE)
        self.chunk = process_pubmed_abstract(self.raw)

    def test_returns_chunk(self) -> None:
        assert self.chunk is not None

    def test_chunk_id(self) -> None:
        assert self.chunk is not None
        assert self.chunk.chunk_id == "PMID:35989428"

    def test_source_fields(self) -> None:
        assert self.chunk is not None
        assert self.chunk.source_type == "pubmed"
        assert self.chunk.source_id == "35989428"
        assert self.chunk.section is None

    def test_content_includes_all_parts(self) -> None:
        assert self.chunk is not None
        content = self.chunk.content
        assert "Dupilumab in atopic dermatitis" in content
        assert "John A Smith" in content
        assert "Experimental Dermatology" in content
        assert "2022" in content
        assert "BACKGROUND:" in content
        assert "CONCLUSIONS:" in content

    def test_metadata_fields(self) -> None:
        assert self.chunk is not None
        meta = self.chunk.metadata
        assert meta.journal == "Experimental Dermatology"
        assert meta.year == "2022"
        assert meta.authors == ["John A Smith", "Jane B Doe", "Robert C Johnson"]

    def test_missing_pmid_returns_none(self) -> None:
        assert process_pubmed_abstract({}) is None

    def test_author_list_capped_at_five(self) -> None:
        raw: dict[str, Any] = {
            "pmid": "99999",
            "title": "T",
            "abstract": "A",
            "authors": [f"Author {i}" for i in range(8)],
        }
        chunk = process_pubmed_abstract(raw)
        assert chunk is not None
        # Content should have at most 5 authors
        assert "Author 5" not in chunk.content
        assert "Author 0" in chunk.content


# ── process_raw_file ──────────────────────────────────────────────────────────


class TestProcessRawFile:
    def test_ct_file(self) -> None:
        chunks = process_raw_file(CT_FIXTURE)
        assert len(chunks) > 0
        assert all(c.source_type == "clinicaltrials" for c in chunks)

    def test_pubmed_file(self) -> None:
        chunks = process_raw_file(PUBMED_FIXTURE)
        assert len(chunks) == 1
        assert chunks[0].source_type == "pubmed"

    def test_unknown_source_type_returns_empty(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"source_type": "unknown", "raw": {}}), encoding="utf-8")
        assert process_raw_file(bad) == []

    def test_invalid_raw_returns_empty(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad2.json"
        bad.write_text(
            json.dumps({"source_type": "pubmed", "raw": "not-a-dict"}), encoding="utf-8"
        )
        assert process_raw_file(bad) == []


# ── process_corpus (full pipeline) ───────────────────────────────────────────


class TestProcessCorpus:
    def test_writes_jsonl(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        for src in [CT_FIXTURE, CT_NO_RESULTS, PUBMED_FIXTURE]:
            (raw_dir / src.name).write_bytes(src.read_bytes())

        output = tmp_path / "processed" / "chunks.jsonl"
        count = process_corpus(raw_dir, output)

        assert output.exists()
        assert count > 0
        lines = output.read_text(encoding="utf-8").splitlines()
        assert len(lines) == count

    def test_jsonl_deserialises_to_processed_chunk(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        (raw_dir / PUBMED_FIXTURE.name).write_bytes(PUBMED_FIXTURE.read_bytes())

        output = tmp_path / "chunks.jsonl"
        process_corpus(raw_dir, output)

        line = output.read_text(encoding="utf-8").strip()
        chunk = ProcessedChunk.model_validate_json(line)
        assert chunk.chunk_id == "PMID:35989428"

    def test_chunk_ids_are_unique(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        for src in [CT_FIXTURE, CT_NO_RESULTS, PUBMED_FIXTURE]:
            (raw_dir / src.name).write_bytes(src.read_bytes())

        output = tmp_path / "chunks.jsonl"
        process_corpus(raw_dir, output)

        ids = [
            json.loads(line)["chunk_id"]
            for line in output.read_text(encoding="utf-8").splitlines()
        ]
        assert len(ids) == len(set(ids)), "duplicate chunk IDs detected"

    def test_empty_raw_dir_returns_zero(self, tmp_path: Path) -> None:
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        output = tmp_path / "chunks.jsonl"
        count = process_corpus(empty_dir, output)
        assert count == 0
        assert not output.exists()

    def test_overwrites_existing_output(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        (raw_dir / PUBMED_FIXTURE.name).write_bytes(PUBMED_FIXTURE.read_bytes())

        output = tmp_path / "chunks.jsonl"
        output.write_text("stale content", encoding="utf-8")

        process_corpus(raw_dir, output)

        first_line = output.read_text(encoding="utf-8").splitlines()[0]
        assert "stale" not in first_line
        assert "chunk_id" in first_line
