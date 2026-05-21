"""Corpus builder: fetches ClinicalTrials.gov and PubMed documents into data/raw/.

Each document is saved as a JSON file:
  data/raw/ct_<NCTID>.json     — ClinicalTrials.gov study
  data/raw/pubmed_<PMID>.json  — PubMed abstract

The stored envelope is always:
  {"source_type": "clinicaltrials"|"pubmed", "source_id": str, "raw": <payload>}

Running the module is idempotent: existing files are skipped without a network call.
"""

from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx
import structlog

log: structlog.stdlib.BoundLogger = structlog.get_logger(__name__)

# Drugs of interest — atopic dermatitis biologics and JAK inhibitors
DRUGS: list[str] = [
    "dupilumab",
    "tralokinumab",
    "lebrikizumab",
    "nemolizumab",
    "abrocitinib",
    "upadacitinib",
    "baricitinib",
]

CT_BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
PUBMED_SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

_DEFAULT_TIMEOUT = 30.0
# Without API key: NCBI enforces 3 req/s; 0.35 s gives a comfortable margin.
# With API key: limit is 10 req/s; we still sleep 0.1 s to be polite.
_NCBI_DELAY_DEFAULT = 0.35
_NCBI_DELAY_WITH_KEY = 0.10


# ── File-path helpers ────────────────────────────────────────────────────────


def _ct_filepath(raw_dir: Path, nct_id: str) -> Path:
    return raw_dir / f"ct_{nct_id}.json"


def _pubmed_filepath(raw_dir: Path, pmid: str) -> Path:
    return raw_dir / f"pubmed_{pmid}.json"


# ── ClinicalTrials.gov ───────────────────────────────────────────────────────


def fetch_clinical_trials(
    drug: str,
    raw_dir: Path,
    *,
    max_per_drug: int = 4,
    client: httpx.Client | None = None,
) -> list[str]:
    """Fetch CT.gov studies for *drug* + atopic dermatitis condition.

    Returns NCT IDs of files written this call (skips already-present files).
    """
    params: dict[str, str | int] = {
        "query.intr": drug,
        "query.cond": "atopic dermatitis",
        "pageSize": max_per_drug,
        "format": "json",
    }

    _client = client or httpx.Client(timeout=_DEFAULT_TIMEOUT)
    try:
        log.info("ct_fetching", drug=drug, max=max_per_drug)
        response = _client.get(CT_BASE_URL, params=params)
        response.raise_for_status()
        data: dict[str, Any] = response.json()
    except httpx.HTTPError as exc:
        log.error("ct_fetch_failed", drug=drug, error=str(exc))
        return []
    finally:
        if client is None:
            _client.close()

    studies: list[dict[str, Any]] = data.get("studies", [])
    written: list[str] = []

    for study in studies:
        try:
            nct_id: str = study["protocolSection"]["identificationModule"]["nctId"]
        except KeyError:
            log.warning("ct_missing_nct_id", drug=drug)
            continue

        filepath = _ct_filepath(raw_dir, nct_id)
        if filepath.exists():
            log.debug("ct_skipped_exists", nct_id=nct_id)
            continue

        envelope: dict[str, Any] = {
            "source_type": "clinicaltrials",
            "source_id": nct_id,
            "raw": study,
        }
        filepath.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
        log.info("ct_written", nct_id=nct_id, drug=drug)
        written.append(nct_id)

    return written


# ── PubMed ───────────────────────────────────────────────────────────────────


def _search_pubmed(
    drug: str,
    max_results: int,
    api_key: str | None,
    client: httpx.Client,
) -> list[str]:
    """Return PMIDs from PubMed title/abstract search."""
    params: dict[str, str | int] = {
        "db": "pubmed",
        "term": f"{drug}[Title/Abstract] AND atopic dermatitis[Title/Abstract]",
        "retmax": max_results,
        "retmode": "json",
    }
    if api_key:
        params["api_key"] = api_key

    response = client.get(PUBMED_SEARCH_URL, params=params)
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    ids: list[str] = result.get("esearchresult", {}).get("idlist", [])
    return ids


def _parse_pubmed_xml(xml_text: str) -> list[dict[str, Any]]:
    """Parse PubMed efetch XML into a list of structured document dicts."""
    root = ET.fromstring(xml_text)
    docs: list[dict[str, Any]] = []

    for article in root.findall(".//PubmedArticle"):
        citation = article.find("MedlineCitation")
        if citation is None:
            continue

        pmid_el = citation.find("PMID")
        pmid = (pmid_el.text or "").strip() if pmid_el is not None else ""
        if not pmid:
            continue

        art = citation.find("Article")
        if art is None:
            continue

        title_el = art.find("ArticleTitle")
        title = "".join(title_el.itertext()).strip() if title_el is not None else ""

        # Abstract may be structured (multiple labelled sections)
        abstract_parts: list[str] = []
        abstract_el = art.find("Abstract")
        if abstract_el is not None:
            for text_el in abstract_el.findall("AbstractText"):
                label = text_el.get("Label", "")
                text = "".join(text_el.itertext()).strip()
                abstract_parts.append(f"{label}: {text}" if label else text)
        abstract = " ".join(abstract_parts)

        journal = ""
        year = ""
        journal_el = art.find("Journal")
        if journal_el is not None:
            j_title = journal_el.find("Title")
            journal = (j_title.text or "").strip() if j_title is not None else ""
            pub_date = journal_el.find(".//PubDate")
            if pub_date is not None:
                year_el = pub_date.find("Year")
                if year_el is not None and year_el.text:
                    year = year_el.text.strip()
                else:
                    # Some records use MedlineDate ("2022 Jan-Feb")
                    ml = pub_date.find("MedlineDate")
                    if ml is not None and ml.text:
                        year = ml.text[:4]

        authors: list[str] = []
        author_list = art.find("AuthorList")
        if author_list is not None:
            for author in author_list.findall("Author"):
                last = author.find("LastName")
                fore = author.find("ForeName")
                if last is not None and last.text:
                    fore_text = fore.text if fore is not None else None
                    name = f"{fore_text} {last.text}" if fore_text else last.text
                    authors.append(name)

        docs.append(
            {
                "pmid": pmid,
                "title": title,
                "abstract": abstract,
                "journal": journal,
                "year": year,
                "authors": authors,
            }
        )

    return docs


def fetch_pubmed_abstracts(
    drug: str,
    raw_dir: Path,
    *,
    max_per_drug: int = 4,
    api_key: str | None = None,
    client: httpx.Client | None = None,
    _rate_delay: float | None = None,
) -> list[str]:
    """Fetch PubMed abstracts for *drug* + atopic dermatitis.

    Returns PMIDs of files written this call (skips already-present files).

    Args:
        _rate_delay: Override NCBI inter-request sleep; pass 0.0 in tests.
    """
    delay = (
        _rate_delay
        if _rate_delay is not None
        else (_NCBI_DELAY_WITH_KEY if api_key else _NCBI_DELAY_DEFAULT)
    )

    _client = client or httpx.Client(timeout=_DEFAULT_TIMEOUT)
    written: list[str] = []

    try:
        log.info("pubmed_searching", drug=drug, max=max_per_drug)
        pmids = _search_pubmed(drug, max_per_drug, api_key, _client)
        time.sleep(delay)

        new_pmids = [p for p in pmids if not _pubmed_filepath(raw_dir, p).exists()]
        skipped = len(pmids) - len(new_pmids)
        if skipped:
            log.debug("pubmed_skipped_existing", drug=drug, skipped=skipped)

        if not new_pmids:
            return written

        # Batch-fetch all new PMIDs in one efetch call
        fetch_params: dict[str, str] = {
            "db": "pubmed",
            "id": ",".join(new_pmids),
            "retmode": "xml",
            "rettype": "abstract",
        }
        if api_key:
            fetch_params["api_key"] = api_key

        response = _client.get(PUBMED_FETCH_URL, params=fetch_params)
        response.raise_for_status()
        time.sleep(delay)

        for doc in _parse_pubmed_xml(response.text):
            pmid = doc["pmid"]
            filepath = _pubmed_filepath(raw_dir, pmid)
            envelope: dict[str, Any] = {
                "source_type": "pubmed",
                "source_id": pmid,
                "raw": doc,
            }
            filepath.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
            log.info("pubmed_written", pmid=pmid, drug=drug)
            written.append(pmid)

    except httpx.HTTPError as exc:
        log.error("pubmed_fetch_failed", drug=drug, error=str(exc))
    finally:
        if client is None:
            _client.close()

    return written


# ── Orchestrator ─────────────────────────────────────────────────────────────


def build_corpus(
    raw_dir: Path,
    *,
    target_ct: int = 25,
    target_pubmed: int = 25,
    ncbi_api_key: str | None = None,
) -> dict[str, list[str]]:
    """Fetch all corpus documents for all drugs.

    Distributes the target counts across DRUGS evenly; actual counts may be
    slightly above the target because per-drug quotas are rounded up.

    Returns:
        {"ct": [nct_ids_written], "pubmed": [pmids_written]}
    """
    raw_dir.mkdir(parents=True, exist_ok=True)

    per_drug_ct = max(1, -(-target_ct // len(DRUGS)))      # ceiling division
    per_drug_pubmed = max(1, -(-target_pubmed // len(DRUGS)))

    all_ct: list[str] = []
    all_pubmed: list[str] = []

    with httpx.Client(timeout=_DEFAULT_TIMEOUT) as client:
        for drug in DRUGS:
            ct_ids = fetch_clinical_trials(
                drug, raw_dir, max_per_drug=per_drug_ct, client=client
            )
            all_ct.extend(ct_ids)

            pubmed_ids = fetch_pubmed_abstracts(
                drug,
                raw_dir,
                max_per_drug=per_drug_pubmed,
                api_key=ncbi_api_key,
                client=client,
            )
            all_pubmed.extend(pubmed_ids)

    log.info(
        "corpus_complete",
        ct_written=len(all_ct),
        pubmed_written=len(all_pubmed),
        total=len(all_ct) + len(all_pubmed),
    )
    return {"ct": all_ct, "pubmed": all_pubmed}


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os

    from dotenv import load_dotenv

    load_dotenv()

    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            structlog.dev.ConsoleRenderer(),
        ]
    )

    result = build_corpus(
        Path("data/raw"),
        ncbi_api_key=os.environ.get("NCBI_API_KEY"),
    )
    print(
        f"\nDone. Wrote {len(result['ct'])} CT records"
        f" and {len(result['pubmed'])} PubMed records."
    )
