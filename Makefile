.PHONY: setup fetch-corpus process ingest query test lint typecheck clean

setup:
	uv sync --all-groups

fetch-corpus:
	uv run python -m clinical_rag.corpus_builder

process:
	uv run python -m clinical_rag.processor

ingest:
	uv run python -m clinical_rag.ingestion

query:
	@if [ -z "$(Q)" ]; then echo "Usage: make query Q=\"your question here\""; exit 1; fi
	uv run python query.py "$(Q)"

test:
	uv run pytest -v

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy src tests

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -delete
