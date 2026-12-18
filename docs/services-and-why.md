# Services Used in EvalGrid and Why

This document explains every single service and tool inside **EvalGrid v0.1.0** in plain English: **what it does**, **why we chose it**, and **which port it uses**.

All host ports live in the **`3xxxx` range** so EvalGrid never collides with Windows services (`5432`, `5433`, `5434`, `8053`, `11434`), **VeriLoop (`1xxxx`)**, or **SchemaPulse (`2xxxx`)**.

---

## Core Services Table

| Service / Tool | What It Does | Why We Use It Here | Host Port | Local Zero-Docker Fallback |
|---|---|---|---|---|
| **uv + pyproject.toml** | Fast Python package manager and standard project configuration file | Installs dependencies reproducibly (`uv.lock`) in seconds and runs CLI commands cleanly across Windows and Linux | N/A | Always used |
| **FastAPI + Uvicorn** | High-speed Python REST API framework and ASGI web server | Serves `/evaluate`, `/ab/run`, `/drift/*`, `/telemetry/ingest`, Prometheus `/metrics`, and auto-generated Swagger docs (`/docs`) | `38000` | Always used |
| **LangGraph** | Stateful workflow orchestration graph | Runs each evaluation as an explicit auditable pipeline (`normalize -> deterministic -> semantic -> aggregate -> persist`) | In-process | Always used |
| **TimescaleDB (PostgreSQL 16)** | Time-series extension on top of PostgreSQL | Stores every evaluation score as a time-partitioned hypertable so trend queries, drift windows, and Grafana charts stay fast at millions of rows | `35432` | SQLite (`data/evalgrid_local.db`) |
| **PgBouncer** | Lightweight database connection pooler | Prevents bursts of async grading workers from exhausting PostgreSQL connections | `36432` | Not needed for SQLite |
| **YugabyteDB** | Distributed PostgreSQL-compatible SQL database | Mirrors evaluation audit records and A/B promotion decisions into a fault-tolerant ledger suitable for multi-region compliance | `35435` (YSQL), `37000` (Master UI), `39002` (TServer UI) | Disabled in local mode |
| **Redis 7.4 (Streams + Cache)** | In-memory data store supporting durable append-only Streams | Decouples live production traffic (`POST /telemetry/ingest` returns HTTP `202` instantly) from heavy grading work so user latency is never impacted, and caches dashboard summaries | `36379` | In-process deque + memory TTL cache |
| **EvalGrid Async Worker** | Background consumer reading from Redis Streams | Lets you scale grading throughput horizontally (`--scale evalgrid-worker=4`) independently from the API | No port | In-process background thread |
| **Milvus Standalone + etcd** | High-scale vector database (HNSW index) and its metadata coordinator | Indexes golden dataset prompts as vectors to automatically deduplicate synthetic edge cases and find similar past failures | `39530` (gRPC), `39091` (Metrics) | Local NumPy cosine similarity index |
| **MinIO** | S3-compatible object storage | Stores versioned golden dataset snapshots, raw online benchmark downloads, full JSON pairwise A/B statistical reports, and backs Milvus storage | `39000` (S3 API), `39001` (Console) | Local disk (`data/local_objects/`) |
| **Dynamic LLM Adapter** | OpenAI-compatible client with auto-probe and SSE streaming | Connects to `10.210.8.154:8080/v1` (llama.cpp `Gemma-4-26B-A4B`), falls back to Ollama (`qwen2.5:7b` / `llama3:8b`), measures real streaming TTFT, uses `unlimited` token mode by default, and logs every adaptation | External / `11434` | Hybrid deterministic/embedding scorer if offline |
| **vLLM (GPU Profile)** | High-throughput GPU LLM inference engine | Optional self-hosted judge and candidate model server for production clusters with NVIDIA GPUs | `38088` | Disabled unless `--profile gpu` |
| **Angular 22 UI** | Open-source web console behind nginx | Provides login/register authentication, interactive `/evaluate` playground, A/B testing lab, golden datasets view, drift alert controls, LLM tuner, and live log inspector | `34200` | `npm start` on `4200` |
| **Prometheus** | Metrics scraper and time-series store (`monitoring` profile) | Collects live counters and latency histograms from `/metrics` for alerting and capacity planning | `39090` | `/metrics` still served directly |
| **Grafana OSS** | Visualization and dashboarding platform (`monitoring` profile) | Ships with a pre-provisioned EvalGrid dashboard showing total evals, drift alerts, queue depth, faithfulness trends, TTFT, and token cost USD | `33001` | Angular inline SVG chart |
| **Langfuse v2** | Open-source LLM observability and tracing platform (`langfuse` profile) | Records per-evaluation traces and semantic scores so engineers can debug judge verdicts visually | `33000` | No-op when disabled |
| **ELK Stack (Elasticsearch, Logstash, Kibana)** | Centralized log ingestion, indexing, and search (`elk` profile) | Collects structured JSON logs (`llm.adapted`, `drift.alert_triggered`, `eval.completed`, `ab.completed`) for auditing and root-cause search | `39200` (ES), `35000` / `35044` (Logstash), `35601` (Kibana) | JSONL file (`logs/evalgrid.jsonl`) + in-app `/logs` |

---

## Verified Port Separation Across Companion Microservices

<details>
<summary>Port Allocation Map (Windows Host vs VeriLoop vs SchemaPulse vs EvalGrid)</summary>

| Component | Host / Existing | VeriLoop (#3) | SchemaPulse (#2) | EvalGrid (#4) |
|---|---|---|---|---|
| API Server (FastAPI) | `8053` | `18000` | `28000` | `38000` |
| Web UI (Angular) | - | `14200` | `24200` | `34200` |
| PostgreSQL / TimescaleDB | `5432`, `5433`, `5434` | - | `25432` | `35432` |
| PgBouncer Pooler | - | - | `26432` | `36432` |
| YugabyteDB (YSQL / Master / TServer) | - | `15435` / `17000` / `19002` | `25435` / `27000` / `29002` | `35435` / `37000` / `39002` |
| Redis | - | `16379` | `26379` | `36379` |
| MinIO (API / Console) | - | `19000` / `19001` | `29000` / `29001` | `39000` / `39001` |
| Milvus (gRPC / Metrics) | - | `19530` / `19091` | `29530` / `29091` | `39530` / `39091` |
| Prometheus | - | - | `29090` | `39090` |
| Grafana | - | - | - | `33001` |
| Langfuse | - | `13000` | `23000` | `33000` |
| Elasticsearch | - | `19200` | `29200` | `39200` |
| Logstash (HTTP / Beats) | - | `15000` / `15044` | `25000` / `25044` | `35000` / `35044` |
| Kibana | - | `15601` | `25601` | `35601` |
| vLLM (GPU profile) | - | `18080` | `28088` | `38088` |
| Local Ollama | `11434` | Shared | Shared | Shared |

Windows TCP excluded port range verified on host: `50000-50059` (zero overlap with `3xxxx`).

</details>
