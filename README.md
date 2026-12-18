<div align="center">
  <img src="assets/evalgrid-icon.svg" alt="EvalGrid Icon" width="84" height="84" />
  <h1>EvalGrid</h1>
  <p><strong>Automated LLM Evaluation, Benchmarking &amp; Telemetry Engine</strong></p>
  <p>
    <a href="docs/user-guide.md">User Guide</a> &bull;
    <a href="https://github.com/Kennny7/schemapulse">SchemaPulse</a> &bull;
    <a href="https://github.com/Kennny7/veriloop">VeriLoop</a> &bull;
    <a href="LICENSE">MIT License</a>
  </p>
</div>

**Version:** `v0.1.0` | **License:** MIT | **Role:** Service #4 (Automated LLM Evaluation & Telemetry Engine) | **Stack:** FastAPI, LangGraph, TimescaleDB (PostgreSQL 16), PgBouncer, YugabyteDB, Redis Streams, Milvus, MinIO, Prometheus, Grafana, Langfuse, ELK, vLLM, Angular 22

EvalGrid is the automated quality control, benchmarking, and regression testing layer for LLM and RAG microservices. While **SchemaPulse (Service #2)** manages database readiness and **VeriLoop (Service #3)** handles runtime query execution and grounding checks, **EvalGrid (Service #4)** evaluates response accuracy, latency (TTFT and total generation time), token cost, and production drift both offline (before deploying prompt or model changes) and online (asynchronously scoring live production traffic without adding user latency).

This README uses zero emojis and expandable sections so architecture diagrams and directory trees stay easy to scan.

---

## Quick Start (3 Steps)

If you are new to Python, `uv`, Docker, or terminals, open [docs/user-guide.md](docs/user-guide.md). Every single command there is written out in full (including `uv run` in front of every CLI command) so nothing is left out.

### Option A: Zero-Docker Local Mode (Fastest for Demo and Testing)

```powershell
# 1. Install all Python dependencies into a local virtual environment
uv sync --dev

# 2. Copy the safe environment template (or edit .env with your LLM endpoint)
Copy-Item .env.example .env

# 3. Download real public benchmark data (SQuAD v1.1 + TruthfulQA) and seed baseline metrics
uv run evalgrid seed --force-download

# 4. Start the EvalGrid API server on port 38000
uv run evalgrid serve
```

Open `http://127.0.0.1:38000/docs` for the interactive Swagger API explorer.

### Option B: Full Scalable Docker Stack

```powershell
# Core scalable stack (TimescaleDB, PgBouncer, YugabyteDB, Redis Streams, MinIO, etcd, Milvus, API, Async Worker, Angular UI)
.\scripts\start-core.ps1

# Full stack adding Prometheus, Grafana, Langfuse LLM tracing, and ELK (Elasticsearch, Logstash, Kibana)
.\scripts\start-full.ps1
```

Open `http://localhost:34200` for the EvalGrid Angular live demo console, `http://localhost:33001` for Grafana dashboards, and `http://localhost:38000/docs` for Swagger API docs.

---

## Expandable Architecture Overview

<details>
<summary>High-Level System Flow Diagram (Mermaid)</summary>

```mermaid
flowchart LR
    U[User / Presenter / CI Gate] --> UI[Angular 22 Console :34200]
    U --> API[EvalGrid FastAPI :38000]
    APP[Production Apps / VeriLoop :18000] -->|POST /telemetry/ingest 202| API
    UI --> API

    API --> RS[(Redis Streams Queue :36379)]
    RS --> WK[EvalGrid Async Worker]
    API --> LG[LangGraph Evaluation DAG]
    WK --> LG

    LG --> DET[Deterministic Scorer<br/>EM / F1 / JSON Schema / TTFT / Cost]
    LG --> SEM[Semantic & Grounding Scorer<br/>Faithfulness / Relevance / Precision / Recall]
    LG --> LLM[Dynamic LLM Adapter<br/>10.210.8.154 -> Ollama Fallback]

    LG --> TSDB[(TimescaleDB PG16 :35432)]
    API --> PGB[PgBouncer Pooler :36432]
    PGB --> TSDB
    TSDB --> YB[(YugabyteDB Audit Archive :35435)]
    API --> MIL[(Milvus Vector Dedup :39530)]
    API --> MIN[(MinIO Datasets & Reports :39000)]

    API --> PROM[Prometheus :39090]
    PROM --> GRAF[Grafana Dashboards :33001]
    TSDB --> GRAF
    API --> LF[Langfuse Traces :33000]
    API --> LS[Logstash :35000]
    LS --> ES[(Elasticsearch :39200)]
    ES --> KB[Kibana :35601]
```

</details>

<details>
<summary>Block Architecture Breakdown</summary>

```text
+------------------------------------------------------------------------------+
|                       CLIENTS & UPSTREAM INTEGRATIONS                        |
| Angular Console (:34200) | CLI (uv run evalgrid) | VeriLoop #3 | SchemaPulse |
+------------------------------------------------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|                  EVALGRID CONTROL PLANE (:38000) & WORKER                    |
|     FastAPI + JWT/RBAC Auth + Structured JSON Logs + Prometheus /metrics     |
|                                                                              |
|  [1. Multi-Dimensional Scoring]    [2. A/B & Golden Data]   [3. Drift Ops]   |
|   - Exact Match & Token F1          - Pairwise A/B Runner    - Redis Streams |
|   - JSON & Draft 2020-12 Schema     - Win-Rate & Sign Test   - Async Worker  |
|   - Streaming TTFT & Total ms       - Bootstrap 95% CI       - Sliding Z-Test|
|   - Token Cost USD Estimator        - SQuAD & TruthfulQA     - Alert Webhook |
|   - Faithfulness / Relevance        - Synthetic Generator    - Auto-Ack UI   |
|   - Context Precision & Recall      - Milvus Dedup           - Langfuse Trace|
|                                                                              |
|  [Dynamic LLM Auto-Tuner]: Primary -> Fallback, context probe, token-mode    |
+------------------------------------------------------------------------------+
             |                            |                            |
             v                            v                            v
+------------------------+   +------------------------+   +--------------------+
|      DATA LAYER        |   |      MODEL LAYER       |   |   OBSERVABILITY    |
| TimescaleDB     :35432 |   | 10.210.8.154 llama.cpp |   | Prometheus  :39090 |
| PgBouncer       :36432 |   |   (Gemma-4-26B-A4B)    |   | Grafana     :33001 |
| YugabyteDB      :35435 |   | Ollama qwen2.5:7b /    |   | Langfuse    :33000 |
| Redis Streams   :36379 |   |   llama3:8b (fallback) |   | Logstash    :35000 |
| Milvus Vectors  :39530 |   | nomic-embed-text (768) |   | Elastic     :39200 |
| MinIO S3 Store  :39000 |   | vLLM GPU profile:38088 |   | Kibana      :35601 |
+------------------------+   +------------------------+   +--------------------+
```

</details>

<details>
<summary>Project Directory Tree</summary>

```text
EvalGrid/
|-- README.md                               # Project entry point and doc map
|-- LICENSE                                 # MIT License
|-- pyproject.toml                          # uv config, dependencies, CLI script, Ruff & Pytest
|-- uv.lock                                 # Reproducible locked Python dependency graph
|-- Dockerfile                              # Multi-stage production container (non-root user)
|-- docker-compose.yml                      # Full scalable stack (core, monitoring, langfuse, elk, gpu)
|-- .env.example                            # Safe environment variable template (no real secrets)
|-- .github/workflows/
|   |-- ci.yml                              # Lint, Pytest, Angular build, Docker Compose validation
|   `-- release.yml                         # Tag-triggered v* release, wheel, binaries, GHCR image
|-- data/seed/                              # Cached SQuAD v1.1 + TruthfulQA benchmark files
|-- infra/
|   |-- postgres/init-timescaledb.sql       # TimescaleDB hypertables & evaluation schema
|   |-- yugabyte/init-yugabyte.sql          # Distributed YSQL evaluation audit archive tables
|   |-- prometheus/prometheus.yml           # Prometheus scrape targets
|   |-- grafana/                            # Auto-provisioned Grafana datasources & dashboard JSON
|   |-- logstash/pipeline/logstash.conf     # Logstash HTTP/Beats -> Elasticsearch pipeline
|   `-- kibana/README.md                    # Kibana index pattern and KQL query guide
|-- packaging/windows/build.ps1             # PyInstaller executable + Scoop/Choco zip builder
|-- scripts/
|   |-- download_dataset.py                 # Downloads public SQuAD v1.1 & TruthfulQA datasets
|   |-- build_executable.py                 # Cross-platform standalone CLI binary builder
|   |-- start-core.ps1                      # Launches core Docker stack on Windows
|   |-- start-full.ps1                      # Launches core + Grafana + Prometheus + Langfuse + ELK
|   `-- stop-stack.ps1                      # Stops containers cleanly while keeping volumes
|-- src/evalgrid/
|   |-- __init__.py                         # Package version (0.1.0)
|   |-- config.py                           # Pydantic Settings loader
|   |-- logging_setup.py                    # Structured JSON logs + ring buffer + Logstash shipper
|   |-- telemetry.py                        # Prometheus metrics + optional Langfuse v2 tracer
|   |-- auth.py                             # bcrypt hashing, PyJWT tokens, RBAC guards
|   |-- runtime.py                          # Subsystem wiring + in-process demo worker
|   |-- worker.py                           # Standalone Redis Streams async grading worker
|   |-- cli.py                              # Typer CLI (uv run evalgrid ...)
|   |-- llm/adapter.py                      # Dynamic endpoint prober, SSE TTFT meter, auto-tuner
|   |-- storage/                            # database, embeddings, vector_index, object_store,
|   |                                       # cache, queue_stream
|   |-- scoring/                            # deterministic, semantic, pipeline (LangGraph), pairwise
|   |-- datasets/                           # public_loader, synthetic_generator, drift_monitor
|   `-- api/app.py                          # FastAPI REST endpoints (/evaluate, /ab, /drift, etc.)
|-- frontend/                               # Angular 22 open-source live demo & auth console
|-- tests/test_evalgrid.py                  # Automated unit & API integration tests
`-- docs/                                   # Plain-English documentation directory (no emojis)
```

</details>

---

## Documentation Directory

| Guide | Audience | What You Will Find |
|---|---|---|
| [docs/index.md](docs/index.md) | Everyone | Navigation map and quick links |
| [docs/user-guide.md](docs/user-guide.md) | Beginners and non-technical users | Every single command written out in full (never omits `uv run`) |
| [docs/services-and-why.md](docs/services-and-why.md) | Presenters and reviewers | Every service, what it does, **why** it is used, and verified `3xxxx` port map |
| [docs/architecture.md](docs/architecture.md) | Engineers and evaluators | Scoring formulas, LangGraph DAG, async queue, drift math, LLM auto-tuner |
| [docs/demo-playbook.md](docs/demo-playbook.md) | Live presenters | Step-by-step live demo script (single score, live LLM, A/B test, drift alert) |
| [docs/api-reference.md](docs/api-reference.md) | Integrators | REST endpoint reference with PowerShell and `curl` examples |
| [docs/deployment-and-scaling.md](docs/deployment-and-scaling.md) | DevOps and scaling | Docker profiles, RAM sizing, horizontal workers, vLLM GPU mode |
| [docs/observability-and-logging.md](docs/observability-and-logging.md) | Operators and auditors | JSON logs, `llm.adapted` events, Prometheus, Grafana, ELK, Langfuse |
| [docs/security-and-auth.md](docs/security-and-auth.md) | Security reviewers | JWT/RBAC, bcrypt hashing, secrets hygiene, non-root containers |

---

## License

MIT License. See [LICENSE](LICENSE).
