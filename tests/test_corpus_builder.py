"""Tests for corpus_builder.

All HTTP calls are intercepted by pytest-httpx; no real network access occurs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pytest_httpx import HTTPXMock

from clinical_rag.corpus_builder import (
    _parse_pubmed_xml,
    fetch_clinical_trials,
    fetch_pubmed_abstracts,
)

# ── Fixture data ──────────────────────────────────────────────────────────────

CT_SAMPLE: dict[str, Any] = {
    "studies": [
        {
            "protocolSection": {
                "identificationModule": {
                    "nctId": "NCT04345367",
                    "briefTitle": "A Study of Dupilumab in Atopic Dermatitis",
                },
                "statusModule": {"overallStatus": "COMPLETED"},
                "designModule": {"phases": ["PHASE3"]},
                "sponsorCollaboratorsModule": {
                    "leadSponsor": {"name": "Regeneron Pharmaceuticals"}
                },
            }
        },
        {
            "protocolSection": {
                "identificationModule": {
                    "nctId": "NCT03334396",
                    "briefTitle": "Dupilumab Pediatric Atopic Dermatitis",
                },
                "statusModule": {"overallStatus": "COMPLETED"},
            }
        },
    ],
    "totalCount": 2,
}

PUBMED_SEARCH_SAMPLE: dict[str, Any] = {
    "esearchresult": {
        "count": "1",
        "retmax": "4",
        "retstart": "0",
        "idlist": ["35989428"],
    }
}

PUBMED_XML_SAMPLE = """\
<?xml version="1.0" ?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation Status="MEDLINE" Owner="NLM">
      <PMID Version="1">35989428</PMID>
      <Article PubModel="Print-Electronic">
        <Journal>
          <JournalIssue CitedMedium="Internet">
            <PubDate>
              <Year>2022</Year>
              <Month>Dec</Month>
            </PubDate>
          </JournalIssue>
          <Title>Experimental Dermatology</Title>
        </Journal>
        <ArticleTitle>Dupilumab in atopic dermatitis: a systematic review.</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">Atopic dermatitis is a chronic inflammatory skin condition.</AbstractText>
          <AbstractText Label="METHODS">We conducted a systematic review of randomised controlled trials.</AbstractText>
          <AbstractText Label="RESULTS">Dupilumab significantly reduced EASI scores versus placebo.</AbstractText>
          <AbstractText Label="CONCLUSIONS">Dupilumab is effective for moderate-to-severe atopic dermatitis.</AbstractText>
        </Abstract>
        <AuthorList CompleteYN="Y">
          <Author ValidYN="Y">
            <LastName>Smith</LastName>
            <ForeName>John A</ForeName>
          </Author>
          <Author ValidYN="Y">
            <LastName>Doe</LastName>
            <ForeName>Jane B</ForeName>
          </Author>
        </AuthorList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""

# MedlineDate variant (some older records omit Year)
PUBMED_XML_MEDLINEDATE = """\
<?xml version="1.0" ?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation Status="MEDLINE" Owner="NLM">
      <PMID Version="1">99999999</PMID>
      <Article PubModel="Print">
        <Journal>
          <JournalIssue CitedMedium="Print">
            <PubDate>
              <MedlineDate>2019 Jan-Feb</MedlineDate>
            </PubDate>
          </JournalIssue>
          <Title>Journal of Dermatology</Title>
        </Journal>
        <ArticleTitle>Older tralokinumab record.</ArticleTitle>
        <Abstract>
          <AbstractText>Plain abstract with no labels.</AbstractText>
        </Abstract>
        <AuthorList CompleteYN="Y">
          <Author ValidYN="Y">
            <LastName>Jones</LastName>
          </Author>
        </AuthorList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""


# ── _parse_pubmed_xml unit tests ──────────────────────────────────────────────


def test_parse_pubmed_xml_fields() -> None:
    docs = _parse_pubmed_xml(PUBMED_XML_SAMPLE)

    assert len(docs) == 1
    doc = docs[0]
    assert doc["pmid"] == "35989428"
    assert "Dupilumab in atopic dermatitis" in doc["title"]
    assert "BACKGROUND:" in doc["abstract"]
    assert "CONCLUSIONS:" in doc["abstract"]
    assert doc["journal"] == "Experimental Dermatology"
    assert doc["year"] == "2022"
    assert doc["authors"] == ["John A Smith", "Jane B Doe"]


def test_parse_pubmed_xml_medlinedate_fallback() -> None:
    docs = _parse_pubmed_xml(PUBMED_XML_MEDLINEDATE)

    assert len(docs) == 1
    assert docs[0]["year"] == "2019"
    assert docs[0]["authors"] == ["Jones"]  # ForeName absent → LastName only


def test_parse_pubmed_xml_empty() -> None:
    docs = _parse_pubmed_xml("<PubmedArticleSet></PubmedArticleSet>")
    assert docs == []


# ── ClinicalTrials fetch tests ────────────────────────────────────────────────


def test_fetch_ct_writes_files(httpx_mock: HTTPXMock, tmp_path: Path) -> None:
    httpx_mock.add_response(json=CT_SAMPLE)

    written = fetch_clinical_trials("dupilumab", tmp_path)

    assert set(written) == {"NCT04345367", "NCT03334396"}
    assert (tmp_path / "ct_NCT04345367.json").exists()
    assert (tmp_path / "ct_NCT03334396.json").exists()


def test_fetch_ct_file_envelope(httpx_mock: HTTPXMock, tmp_path: Path) -> None:
    httpx_mock.add_response(json=CT_SAMPLE)

    fetch_clinical_trials("dupilumab", tmp_path)

    payload: dict[str, Any] = json.loads(
        (tmp_path / "ct_NCT04345367.json").read_text(encoding="utf-8")
    )
    assert payload["source_type"] == "clinicaltrials"
    assert payload["source_id"] == "NCT04345367"
    assert "raw" in payload
    assert payload["raw"]["protocolSection"]["identificationModule"]["nctId"] == "NCT04345367"


def test_fetch_ct_idempotent(httpx_mock: HTTPXMock, tmp_path: Path) -> None:
    httpx_mock.add_response(json=CT_SAMPLE)
    httpx_mock.add_response(json=CT_SAMPLE)

    first = fetch_clinical_trials("dupilumab", tmp_path)
    second = fetch_clinical_trials("dupilumab", tmp_path)

    assert len(first) == 2
    assert second == []  # both files already on disk


def test_fetch_ct_handles_http_error(httpx_mock: HTTPXMock, tmp_path: Path) -> None:
    httpx_mock.add_response(status_code=500)

    written = fetch_clinical_trials("dupilumab", tmp_path)

    assert written == []
    assert list(tmp_path.iterdir()) == []


def test_fetch_ct_skips_study_missing_nct_id(httpx_mock: HTTPXMock, tmp_path: Path) -> None:
    broken: dict[str, Any] = {
        "studies": [{"protocolSection": {"identificationModule": {}}}],
        "totalCount": 1,
    }
    httpx_mock.add_response(json=broken)

    written = fetch_clinical_trials("dupilumab", tmp_path)

    assert written == []


# ── PubMed fetch tests ────────────────────────────────────────────────────────


def test_fetch_pubmed_writes_file(httpx_mock: HTTPXMock, tmp_path: Path) -> None:
    httpx_mock.add_response(json=PUBMED_SEARCH_SAMPLE)
    httpx_mock.add_response(text=PUBMED_XML_SAMPLE, headers={"Content-Type": "application/xml"})

    written = fetch_pubmed_abstracts("dupilumab", tmp_path, _rate_delay=0.0)

    assert "35989428" in written
    assert (tmp_path / "pubmed_35989428.json").exists()


def test_fetch_pubmed_file_envelope(httpx_mock: HTTPXMock, tmp_path: Path) -> None:
    httpx_mock.add_response(json=PUBMED_SEARCH_SAMPLE)
    httpx_mock.add_response(text=PUBMED_XML_SAMPLE, headers={"Content-Type": "application/xml"})

    fetch_pubmed_abstracts("dupilumab", tmp_path, _rate_delay=0.0)

    payload: dict[str, Any] = json.loads(
        (tmp_path / "pubmed_35989428.json").read_text(encoding="utf-8")
    )
    assert payload["source_type"] == "pubmed"
    assert payload["source_id"] == "35989428"
    raw = payload["raw"]
    assert raw["pmid"] == "35989428"
    assert raw["abstract"] != ""
    assert raw["year"] == "2022"


def test_fetch_pubmed_idempotent(httpx_mock: HTTPXMock, tmp_path: Path) -> None:
    # First call: search + fetch (2 requests)
    httpx_mock.add_response(json=PUBMED_SEARCH_SAMPLE)
    httpx_mock.add_response(text=PUBMED_XML_SAMPLE, headers={"Content-Type": "application/xml"})
    # Second call: search only (PMID already on disk → no efetch)
    httpx_mock.add_response(json=PUBMED_SEARCH_SAMPLE)

    first = fetch_pubmed_abstracts("dupilumab", tmp_path, _rate_delay=0.0)
    second = fetch_pubmed_abstracts("dupilumab", tmp_path, _rate_delay=0.0)

    assert len(first) == 1
    assert second == []


def test_fetch_pubmed_empty_search_result(httpx_mock: HTTPXMock, tmp_path: Path) -> None:
    empty: dict[str, Any] = {"esearchresult": {"count": "0", "idlist": []}}
    httpx_mock.add_response(json=empty)

    written = fetch_pubmed_abstracts("dupilumab", tmp_path, _rate_delay=0.0)

    assert written == []


def test_fetch_pubmed_handles_http_error(httpx_mock: HTTPXMock, tmp_path: Path) -> None:
    httpx_mock.add_response(status_code=503)

    written = fetch_pubmed_abstracts("dupilumab", tmp_path, _rate_delay=0.0)

    assert written == []
    assert list(tmp_path.iterdir()) == []
