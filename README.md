# clinical-rag

RAG system for atopic dermatitis clinical evidence retrieval.  
Ingests ClinicalTrials.gov and PubMed records, embeds with Voyage AI, retrieves via pgvector, and generates grounded answers with source citations using Claude.

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        CT[ClinicalTrials.gov]
        PM[PubMed]
    end

    subgraph Ingest
        CB["1 · Corpus Builder"] --> RAW[(data/raw/)]
        RAW --> DP["2 · Document Processor"]
        DP --> CHUNKS[(data/processed/chunks.jsonl)]
        CHUNKS --> ING["3 · Vector Store Ingestion"]
    end

    subgraph Store
        PG[(pgvector / Postgres)]
    end

    subgraph Query
        Q([User Query]) --> RET["4 · Retrieval"]
        RET --> GEN["5 · Generation · Claude Sonnet"]
        GEN --> ANS([Structured Answer + Citations])
    end

    CT --> CB
    PM --> CB
    VAI[Voyage AI] --> ING
    VAI --> RET
    ING --> PG
    PG --> RET
```

### Component map

| # | Module | Role |
|---|--------|------|
| 1 | `corpus_builder.py` | Fetch raw JSON from CT.gov v2 API + PubMed E-utilities |
| 2 | `processor.py` | Chunk and normalise into `chunks.jsonl` with stable IDs |
| 3 | `ingestion.py` | Embed (Voyage AI) + upsert to pgvector |
| 4 | `retrieval.py` | Cosine-similarity search + optional reranking |
| 5 | `generation.py` | Build RAG prompt, call Claude, return structured answer |
| 6 | `query.py` (CLI) | End-to-end pipeline: question → printed answer with citations |

---

## Setup

**Prerequisites:** Python 3.11+, `uv`, Docker (for pgvector)

```bash
# 1 — install dependencies
make setup

# 2 — copy and populate secrets
cp .env.example .env
# fill in VOYAGE_API_KEY and ANTHROPIC_API_KEY at minimum

# 3 — start pgvector
docker compose up -d

# 4 — fetch corpus (~50 documents, ~2 min)
make fetch-corpus

# 5 — process into chunks
make process

# 6 — embed and ingest into pgvector
make ingest

# 7 — run a query
make query Q="What are the primary efficacy endpoints for dupilumab in atopic dermatitis?"
```

---

## Corpus

Seven drugs across biologics and JAK inhibitors:

| Drug | Class |
|------|-------|
| dupilumab | IL-4/IL-13 biologic |
| tralokinumab | IL-13 biologic |
| lebrikizumab | IL-13 biologic |
| nemolizumab | IL-31 biologic |
| abrocitinib | JAK1 inhibitor |
| upadacitinib | JAK1 inhibitor |
| baricitinib | JAK1/2 inhibitor |

Sources: ~25 ClinicalTrials.gov records (NCT IDs) + ~25 PubMed abstracts (PMIDs).

---

## Example queries

```
make query Q="What response rates did dupilumab achieve in the SOLO-1 and SOLO-2 trials?"
make query Q="How does the safety profile of abrocitinib compare to upadacitinib?"
make query Q="Which trials enrolled patients with inadequate response to topical corticosteroids?"
```

---

## Development

```bash
make test       # pytest
make lint       # ruff
make typecheck  # mypy --strict
```

---

## Production notes

See [PRODUCTION.md](PRODUCTION.md).
