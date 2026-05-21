"""CLI entry point: answer a clinical question using the full RAG pipeline.

Usage:
    uv run python -m clinical_rag.query "What is the EASI-75 rate for dupilumab?"

    # With filters and reranking:
    uv run python -m clinical_rag.query \\
        --source-type pubmed \\
        --year-min 2020 \\
        --year-max 2024 \\
        --rerank \\
        "What adverse events are reported for tralokinumab?"

Reads connection settings from environment variables (or a .env file):
    ANTHROPIC_API_KEY   required
    VOYAGE_API_KEY      required
    POSTGRES_HOST       default: localhost
    POSTGRES_PORT       default: 5432
    POSTGRES_DB         default: clinical_rag
    POSTGRES_USER       default: rag_user
    POSTGRES_PASSWORD   default: changeme
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Literal

import structlog
from dotenv import load_dotenv

from clinical_rag.generation import format_answer, generate
from clinical_rag.models import RetrievalFilter
from clinical_rag.retrieval import retrieve

# ── Logging ───────────────────────────────────────────────────────────────────

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ]
)

log: structlog.stdlib.BoundLogger = structlog.get_logger(__name__)


# ── Source URL helpers ────────────────────────────────────────────────────────


def _source_url(source_type: str, source_id: str) -> str:
    if source_type == "clinicaltrials":
        return f"https://clinicaltrials.gov/study/{source_id}"
    # pubmed
    return f"https://pubmed.ncbi.nlm.nih.gov/{source_id}/"


# ── Config helpers ────────────────────────────────────────────────────────────


def _db_url() -> str:
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    db = os.environ.get("POSTGRES_DB", "clinical_rag")
    user = os.environ.get("POSTGRES_USER", "rag_user")
    pwd = os.environ.get("POSTGRES_PASSWORD", "changeme")
    return f"postgresql://{user}:{pwd}@{host}:{port}/{db}"


def _require_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        print(f"Error: {name} environment variable is not set.", file=sys.stderr)
        sys.exit(1)
    return value


# ── Argument parsing ──────────────────────────────────────────────────────────


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Query the clinical RAG system for atopic dermatitis evidence.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("question", help="Clinical question to answer.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        metavar="N",
        help="Number of chunks to retrieve (default: 10).",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        default=False,
        help="Enable Voyage cross-encoder reranking (improves quality, adds latency).",
    )
    parser.add_argument(
        "--source-type",
        choices=["clinicaltrials", "pubmed"],
        default=None,
        help="Restrict retrieval to one source type.",
    )
    parser.add_argument(
        "--year-min",
        type=int,
        default=None,
        metavar="YEAR",
        help="Minimum publication/completion year.",
    )
    parser.add_argument(
        "--year-max",
        type=int,
        default=None,
        metavar="YEAR",
        help="Maximum publication/completion year.",
    )
    parser.add_argument(
        "--phase",
        default=None,
        metavar="PHASE",
        help="Trial phase substring filter (e.g. 'PHASE3', '2').",
    )
    parser.add_argument(
        "--model",
        default="claude-sonnet-4-5",
        help="Claude model ID for generation (default: claude-sonnet-4-5).",
    )
    parser.add_argument(
        "--voyage-model",
        default="voyage-3-large",
        help="Voyage embedding model (default: voyage-3-large).",
    )
    parser.add_argument(
        "--show-chunks",
        action="store_true",
        default=False,
        help="Print retrieved chunks before the answer.",
    )
    return parser


# ── Main ──────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    load_dotenv()

    parser = _build_parser()
    args = parser.parse_args(argv)

    anthropic_key = _require_env("ANTHROPIC_API_KEY")
    voyage_key = _require_env("VOYAGE_API_KEY")

    source_type: Literal["clinicaltrials", "pubmed"] | None = args.source_type
    filters = RetrievalFilter(
        source_type=source_type,
        year_min=args.year_min,
        year_max=args.year_max,
        phase=args.phase,
    )

    log.info("pipeline_start", question=args.question, top_k=args.top_k, rerank=args.rerank)

    # ── Stage 1: Retrieve ─────────────────────────────────────────────────────
    chunks = retrieve(
        args.question,
        db_url=_db_url(),
        voyage_api_key=voyage_key,
        top_k=args.top_k,
        filters=filters,
        rerank=args.rerank,
        voyage_model=args.voyage_model,
    )

    if args.show_chunks:
        print(f"\n{'─' * 60}")
        print(f"Retrieved {len(chunks)} chunk(s):")
        for i, c in enumerate(chunks, 1):
            url = _source_url(c.source_type, c.source_id)
            print(f"\n  [{i}] score={c.score:.3f}  {c.source_type.upper()} {c.source_id}")
            print(f"       {c.metadata.title}")
            print(f"       {url}")
            if c.section:
                print(f"       section: {c.section}")
            print(f"       {c.content[:200]}{'...' if len(c.content) > 200 else ''}")
        print(f"{'─' * 60}\n")

    # ── Stage 2: Generate ─────────────────────────────────────────────────────
    answer = generate(
        args.question,
        chunks,
        anthropic_api_key=anthropic_key,
        model=args.model,
    )

    # ── Output ────────────────────────────────────────────────────────────────
    print(f"\nQuestion: {args.question}\n")
    print(format_answer(answer))

    # Append source URLs to citations
    if not answer.abstain and answer.citations:
        print("\nSource URLs:")
        for cit in answer.citations:
            url = _source_url(cit.source_type, cit.source_id)
            print(f"  {cit.source_type.upper()} {cit.source_id}: {url}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
