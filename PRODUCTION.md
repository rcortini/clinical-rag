# Production readiness notes

This accelerator is intentionally local-first. The items below describe where each
out-of-scope concern would slot in for a production deployment.

---

## Web UI
Replace `query.py` CLI with a FastAPI service. The `generation.py` module already
returns a Pydantic model; expose it as a POST `/query` endpoint. Add streaming via
Server-Sent Events (Claude's streaming API) and a React front-end consuming the stream.

## Multi-tenant data isolation
Add a `tenant_id` column to the `chunks` table and include it in every SQL filter.
At the API layer, derive `tenant_id` from the authenticated JWT claim. Row-level security
in Postgres (`CREATE POLICY`) enforces the boundary at the DB layer even if application
code has a bug.

## PHI redaction
The current corpus contains only public trial data; no PHI is present.
For a deployment that ingests de-identified EHR notes or CSRs, add a pre-processing
stage before `corpus_builder.py` writes to `data/raw/`. Candidate tools:
Microsoft Presidio (open-source) or AWS Comprehend Medical's PHI detection.
The redaction stage should run as an isolated Lambda or container with no outbound
network access to prevent exfiltration.

## Streaming responses
`generation.py` calls `client.messages.create(...)` synchronously. Switch to
`client.messages.stream(...)` and yield tokens through the FastAPI `StreamingResponse`.
No change to the Pydantic output schema is needed — assemble the structured object
client-side from the completed stream.

## Production observability
Current logging: structured JSON via `structlog` to stdout.
For production:
- **Metrics**: instrument retrieval latency, rerank calls, token counts with
  `prometheus-client`; scrape from ECS/k8s.
- **Tracing**: add OpenTelemetry spans around each pipeline stage; export to
  Jaeger or AWS X-Ray.
- **LLM observability**: LangSmith or Weave for prompt/response logging,
  latency histograms, and citation accuracy tracking.
- **Embedding drift**: schedule a weekly job that re-runs a golden query set and
  compares top-K chunk overlap; alert if cosine similarity drops.

## AWS deployment
| Component | AWS service |
|-----------|-------------|
| pgvector | Aurora Postgres Serverless v2 with `pgvector` extension |
| Embeddings (Voyage AI) | remains external API; add VPC NAT for egress |
| Claude API | Amazon Bedrock (claude-sonnet-4-6 via Bedrock) or direct Anthropic API |
| Corpus builder / ingestion | ECS Fargate task on a schedule (EventBridge) |
| Query API | ECS Fargate service behind an ALB |
| Secrets | AWS Secrets Manager; inject as env vars at task launch |
| CI/CD | GitHub Actions → ECR → ECS rolling deploy |

## Corpus freshness
The corpus builder is idempotent but not incremental — it does not detect updated
records. For production, add a `fetched_at` field to each raw file and a cron job
that re-fetches records older than 30 days, triggering re-processing and re-ingestion
for changed documents only.

## Access control on the vector store
Voyage embeddings are 1024-dimensional float32 vectors stored publicly within the
Postgres table. In a multi-user deployment, restrict `SELECT` on the `chunks` table
to the application role only; never expose pgvector directly to the query layer
without the tenant filter in place.
