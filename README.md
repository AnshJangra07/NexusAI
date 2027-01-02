# NexusAI

A multi-tenant enterprise document question-answering platform using retrieval-augmented generation (RAG). NexusAI combines hybrid vector/keyword search, cross-encoder reranking, source-cited answers, optional agentic query planning, and reproducible retrieval and generation evaluation.

## Architecture

```mermaid
flowchart TD
    UI["Next.js / React"] --> API["FastAPI · JWT · tenant scope"]
    API --> SQL["MySQL · document registry / organizations / users"]
    API --> REDIS["Redis · rate limiting"]
    API --> ING["Upload · parsing / OCR"]
    ING --> SPLIT["Text splitting · BGE-M3 embeddings · BM25"]
    SPLIT --> DB["Qdrant · HNSW + sparse index"]
    API --> MODE{"RAG workflow"}
    MODE -->|Default| CLASSIC["Classic RAG"]
    MODE -->|Optional| AGENT["LangGraph · routing / query decomposition"]
    MODE -->|Experimental| ADAPT["Adaptive routing"]
    ADAPT --> CLASSIC
    ADAPT --> AGENT
    CLASSIC --> RET["Hybrid retrieval · RRF"]
    AGENT --> RET
    RET <--> DB
    RET --> RERANK["BGE cross-encoder reranking"]
    RERANK --> GEN["LangChain LCEL · structured generation"]
    GEN --> ANSWER["Cited answer or abstention"]
    ANSWER --> UI
    GEN -.-> OBS["Optional metadata-only Langfuse / LangSmith"]
```

| Layer | Technology |
|---|---|
| Application | FastAPI, Pydantic, Next.js, React |
| Retrieval | Qdrant, HNSW ANN, BM25, reciprocal rank fusion, BAAI/bge-m3 |
| Ranking | BAAI/bge-reranker-v2-m3 |
| LLM orchestration | LangChain LCEL, LangGraph, structured outputs, Tenacity |
| Model providers | Groq (evaluated), OpenAI, Gemini, Hugging Face |
| Storage & security | MySQL, SQLAlchemy, Alembic, JWT authentication, tenant-scoped retrieval |
| Reliability | Redis rate limiting, health endpoints, optional metadata-only tracing |
| Evaluation | DeepEval, MLflow, paired retrieval regression and evidence alignment |

**Workflow selection:** `RAG_WORKFLOW=classic` is the default. `agentic` adds query routing and decomposition, with independently configurable diagnostics. `adaptive` uses a direct routed path where applicable and otherwise uses the agentic path; it has not yet been benchmarked end to end. Evidence assessment, empty-retrieval retry and answer verification remain opt-in. Verification is diagnostic, not a guarantee of factual correctness.

## Run locally with Docker Compose

Requirements: Docker Desktop with Compose v2, enough disk and memory for local model inference, a Groq API key, and Python 3.11+ for generating local secrets. The release stack is a **fresh, CPU-based, localhost-only demo**. Existing MySQL/Qdrant benchmark volumes and native .env are not mounted. The backend build and first model download can be large.

From the repository root, create a private release environment file once (PowerShell):

```powershell
@'
from pathlib import Path
from secrets import token_hex

text = Path(".env.release.example").read_text()
for key in ("MYSQL_ROOT_PASSWORD", "MYSQL_PASSWORD", "AUTH_JWT_SECRET_KEY"):
    text = text.replace(f"{key}=\n", f"{key}={token_hex(32)}\n")
with Path(".env.release").open("x", encoding="utf-8") as file:
    file.write(text)
'@ | python -
notepad .env.release
```

Save your actual Groq API key in `GROQ_API_KEY`; never commit this file. Optionally set `HF_TOKEN` for downloads. Keep the generated MySQL password URL-safe.

```powershell
docker compose --env-file .env.release -f compose.release.yaml config --quiet
docker compose --env-file .env.release -f compose.release.yaml up --build -d
docker compose --env-file .env.release -f compose.release.yaml ps
Invoke-RestMethod http://127.0.0.1:8001/api/v1/health/ready
```

- Web app: [http://127.0.0.1:3001](http://127.0.0.1:3001)
- API documentation: [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)
- Smoke test: register or log in, select an organization and knowledge base through the UI, upload a small text or PDF document, ask a supported question, inspect citations, then ask a question not answered by the document. The first upload/query may load models and take longer. Readiness checks MySQL and Redis; the UI test also exercises actual retrieval and generation.

Stop the demo while retaining data:

```powershell
docker compose --env-file .env.release -f compose.release.yaml down
```

Do not use `down -v` if you intend to retain data. The demo uses a separate project name and host ports 3001/8001; it does not publish database ports. For public deployment, configure HTTPS, secrets, authorization, network policy and resource limits. The single API replica runs Alembic at startup; replicated deployments need a separate migration job.

## Native development (including CUDA)

Keep your existing working .env, database, collections and model configuration. For a **fresh** environment:

1. Install Python 3.11+, uv, Node 22, pnpm, Docker and Tesseract OCR (for scanned documents). Run `uv sync --locked --extra observability`.
2. Copy .env.example to .env and .env.docker.example to .env.docker only if absent. Replace placeholders with strong URL-safe passwords and a random JWT secret, match `DATABASE_URL` to MySQL credentials, and set `GROQ_API_KEY`.
3. Start MySQL with `docker compose up -d mysql` and Qdrant with `docker compose -f compose.qdrant.yaml up -d`. Start Redis if not running: `docker run -d --name nexus-redis-dev -p 127.0.0.1:6379:6379 redis:7.4-alpine`.
4. Set `QDRANT_URL=http://127.0.0.1:6333` and `QDRANT_RETRIEVAL_MODE=hybrid` for a fresh knowledge base or an already migrated hybrid index. Never switch an existing legacy collection without completing its migration. CUDA users with compatible PyTorch may set `EMBEDDING_DEVICE=cuda`, `RERANKER_DEVICE=cuda` and `RERANKER_FP16=true`.
5. Run migrations and start the application in separate terminals:

```powershell
uv run --no-sync alembic upgrade head
uv run --no-sync uvicorn backend.app.main:app --reload
```

```powershell
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

Open http://127.0.0.1:3000. The native API runs on port 8000. For optional tracing, configure the Langfuse credentials and `RAG_LANGFUSE_ENABLED=true` locally. The trace export is metadata-only by design.

## Evaluation results

Experiments use a **sampled subset**, not the full [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) v1.0.0 release. The retained [corpus manifest](evals/data/multisource_v1/manifest.json) records 3,144 documents (1,144 Confluence, 1,000 GitHub, 1,000 Jira), 19,877 chunks, and 198 questions (178 answerable, 20 unanswerable). Chunk size/overlap: 1,500/200 characters.

### Retrieval benchmark — 178 answerable questions

Selected experimental configuration: BGE-M3 + BM25, Qdrant server HNSW (ef=128), BGE cross-encoder (30 candidates), top-10 results, tested with CUDA. Relevance is measured against expected **document IDs**, not necessarily exact answer-containing spans.

| Metric | Score |
|---|---:|
| Recall@5 | 86.54% |
| Recall@10 | 92.20% |
| Precision@5 | 24.16% |
| Precision@10 | 13.76% |
| Hit@5 | 92.13% |
| Hit@10 | 94.38% |
| MRR@10 | 0.8502 |
| nDCG@10 | 0.8475 |
| Mean / median retrieval latency | 2.38 s / 2.32 s |
| p95 retrieval latency | 2.68 s |

[Retrieval report](evals/reports/multisource_candidate_30_metrics.json) · [Quality gate](evals/reports/multisource_candidate_30_gate.json)

Mean retrieval latency dropped from 11.42 s (initial multisource) to 3.41 s (Qdrant server/ANN) to 2.38 s (30 candidates): approximately **79% lower latency** across the combined changes, not from ANN alone. Recall@10 moved from 92.78% to 92.20%. Final Hit@10 is below the configured 95% minimum, so the quality gate **did not fully pass**. A 20-candidate pool was faster (1.46 s) but gave slightly lower Recall@10; 30 was selected as a quality/latency compromise.

[ANN benchmark](evals/reports/ann_benchmark_v1.json) · [Initial report](evals/reports/multisource_v1_metrics.json) · [Server/ANN report](evals/reports/multisource_v2_ann_metrics.json)

Evidence-level evaluation using text anchors avoids relying on unstable chunk IDs when chunking changes. On the earlier 64-question Confluence-only sample, V3B EvidenceRecall@10 was 72.86% and FullEvidenceCoverage@10 was 54.69%. The evidence labels still need independent review; these scores are diagnostic and not comparable to document-level recall. [Evidence report](evals/reports/evidence_v3b_full.json).

### Generation pilot — 15 paired questions

| Metric | Classic | Agentic | Coverage (per workflow) |
|---|---:|---:|---:|
| Answer correctness (mean) | 76% | 75% | 10/10 answerable |
| Answer correctness pass rate | 70% | 70% | 10/10 |
| Abstention correctness | 100% | 100% | 5/5 unanswerable |
| Provider method calls | 15 | 49 | 15 questions |
| Mean latency excluding deliberate throttle | 6.34 s | 7.43 s | 15 questions |

The agentic pilot did not improve aggregate answer correctness and consumed more provider calls. Classic remains the default. [Correctness report](evals/reports/multisource_v3_correctness.json) · [Classic run](evals/reports/multisource_classic_pilot_v3_full.summary.json) · [Agentic run](evals/reports/multisource_agentic_pilot_v3_full.summary.json).

The incomplete faithfulness and answer relevancy pilot scored 83.33% (6/10) and 80% (5/10), respectively, for both workflows at the latest checkpoint. These are **partial results**, not full benchmark claims. All benchmark figures are historical results recorded before final framework cleanup, not a full rebenchmark of the release or CPU Docker stack. Raw corpus downloads, runs and checkpoints stay local; selected reference reports and manifest remain tracked.

## Tests

```powershell
uv run --no-sync python -m pytest -q tests/test_groq_llm_provider.py tests/test_gemini_llm_provider.py tests/test_framework_rag.py tests/test_agentic_api.py tests/test_generation_collection.py tests/test_langfuse_tracing.py tests/test_retrieval_regression.py
```

GitHub Actions runs these targeted offline backend tests and frontend type-check/build on pushes and pull requests. Full retrieval/generation benchmarks and live integration checks remain separate because they require indexed data, models or provider quotas.

## Repository map

- `backend/app/` — API, ingestion, embeddings, vector stores, retrieval, generation and workflow orchestration.
- `frontend/` — Next.js web application.
- `migrations/` — MySQL schema migrations.
- `evals/` — benchmark preparation, retrieval/evidence/generation scoring, quality gates and experiment tracking.
- `tests/` — regression and optional integration tests.
