-- Enable pgvector extension (image ships with it; this creates it in the DB)
CREATE EXTENSION IF NOT EXISTS vector;

-- Schema created by the ingestion script (src/clinical_rag/ingestion.py).
-- This file is the Docker entrypoint init; the full DDL lives in the ingestion module
-- so it stays colocated with the code that owns the schema.
