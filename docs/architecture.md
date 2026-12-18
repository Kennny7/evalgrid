# EvalGrid Architecture Deep Dive

This guide describes the internal scoring mathematics, LangGraph pipeline, async Redis Streams design, synthetic dataset curation, drift alerting, and dynamic LLM auto-tuner.

---

<details>
<summary>LangGraph Evaluation DAG Flow (Mermaid)</summary>

```mermaid
flowchart TD
    IN[Request / Live Stream Event] --> N1[normalize<br/>Trim text, defaults, IDs]
    N1 --> N2[deterministic<br/>EM, Token F1, JSON Schema, TTFT, Cost]
    N2 --> N3[semantic<br/>Faithfulness, Answer Relevance,<br/>Context Precision/Recall, optional LLM Judge]
    N3 --> N4[aggregate<br/>Weighted composite + JSON hard gate]
    N4 --> N5[persist<br/>TimescaleDB/SQLite + Yugabyte mirror<br/>+ Prometheus + Langfuse + JSONL/ELK]
    N5 --> OUT[Scored Evaluation Record]
```

</details>

<details>
<summary>Async Live Traffic & Drift Pipeline (Block Diagram)</summary>

```text
Live App / VeriLoop / Demo Client
        |
        |  POST /telemetry/ingest  (returns HTTP 202 immediately; zero added user latency)
        v
Redis Streams ("evalgrid:live_traffic")   [Local fallback: in-process deque]
        |
        |  XREADGROUP (consumer group: evalgrid-graders)
        v
EvalGrid Worker(s)  (horizontally scalable Docker replicas)
        |
        v
LangGraph Evaluation DAG  --->  TimescaleDB Hypertable ("eval_results")
        |
        v
Sliding-Window Drift Monitor (baseline window vs recent window)
        |
        +-- healthy  --> update Prometheus gauges & Grafana panels
        +-- warning  --> persist alert, emit log "drift.alert_triggered"
        +-- critical --> persist alert, emit ERROR log, optional DRIFT_WEBHOOK_URL POST
```

</details>

<details>
<summary>Package Module Tree</summary>

```text
src/evalgrid/
|-- config.py               # Environment settings (Pydantic Settings)
|-- logging_setup.py        # Structured JSONL + ring buffer + Logstash HTTP shipper
|-- telemetry.py            # Prometheus histograms/counters + optional Langfuse v2 tracer
|-- auth.py                 # bcrypt hashing + PyJWT HS256 + RBAC guards
|-- llm/adapter.py          # Endpoint prober, llama.cpp meta.n_ctx reader, SSE TTFT meter
|-- storage/
|   |-- database.py         # TimescaleDB / PostgreSQL 16 + SQLite + YugabyteDB audit mirror
|   |-- embeddings.py       # Ollama nomic-embed-text + OpenAI + deterministic hash fallback
|   |-- vector_index.py     # Milvus HNSW vector dedup + local cosine fallback
|   |-- object_store.py     # MinIO S3 snapshots + local filesystem fallback
|   |-- cache.py            # Redis TTL cache + in-memory fallback
|   `-- queue_stream.py     # Redis Streams consumer group queue + deque fallback
|-- scoring/
|   |-- deterministic.py    # Exact Match, F1, keyword coverage, JSON Schema, latency, USD cost
|   |-- semantic.py         # Atomic claim faithfulness, relevance, AP@K precision, recall, LLM judge
|   |-- pipeline.py         # Compiled LangGraph StateGraph
|   `-- pairwise.py         # Side-by-side A/B runner, scipy sign test, bootstrap 95% CI
|-- datasets/
|   |-- public_loader.py    # SQuAD v1.1 + TruthfulQA downloader & baseline seeder
|   |-- synthetic_generator.py # Converts low-scoring traffic into deduplicated golden cases
|   `-- drift_monitor.py    # Sliding baseline/recent drift detector & alerting
|-- runtime.py              # Wires subsystems + optional in-process worker thread
|-- worker.py               # Standalone Redis Streams worker process
|-- api/app.py              # FastAPI REST API
`-- cli.py                  # Typer CLI entrypoint (uv run evalgrid ...)
```

</details>

---

## 1. Multi-Dimensional Scoring Formulas

Default composite weights (configurable via `.env`):

| Dimension | Default Weight | Purpose |
|---|---|---|
| Deterministic (`exact_match`, `token_f1`, `keywords`, `json_valid`, `schema_valid`) | `0.20` | Objective accuracy and strict contract compliance |
| Faithfulness | `0.35` | Fraction of atomic answer claims strictly entailed by retrieved context (checks invented numbers and negation flips) |
| Answer Relevance | `0.25` | Calibrated cosine similarity + content-token coverage between prompt and response |
| Context Precision | `0.10` | Rank-weighted Average Precision (`AP@K`) verifying relevant passages rank first |
| Context Recall | `0.10` | Fraction of expected ground-truth claims recoverable from retrieved context |

**Hard Schema Gate:** Whenever `json_valid == 0` or `schema_valid == 0`, `overall_score` is capped at `0.45` and `passed` is forced to `false` so broken structured outputs never sneak past CI regression gates.

**RAGAS / DeepEval Parity:** All four core RAG metrics are implemented mathematically with zero heavy PyTorch dependencies so local CPU demos and CI remain fast. When an LLM endpoint is reachable and `use_llm_judge=true`, EvalGrid blends the deterministic-semantic score (`55%`) with the structured LLM-as-a-Judge score (`45%`) and sets `judge_mode` to `llm_judge_hybrid`.

---

## 2. Pairwise A/B & Regression Testing

`POST /ab/run` evaluates every golden case through Variant A and Variant B, records per-case winner/tie using `tie_epsilon=0.015`, then computes:

- **Win Rate**: `b_wins / (a_wins + b_wins)`
- **Exact Two-Sided Sign Test**: `scipy.stats.binomtest(b_wins, a_wins + b_wins, p=0.5)`
- **Bootstrap 95% Confidence Interval**: 2,000 resamples of paired score deltas `(B - A)`
- **Promotion Gate Decision**: `PROMOTE_B`, `REGRESSION_BLOCKED`, `KEEP_A`, or `INCONCLUSIVE`

Every report JSON is saved to **MinIO** (`ab-reports/<run_id>.json`) and mirrored to **YugabyteDB** (`ab_promotion_ledger`) when running in production mode.

---

## 3. Dynamic LLM Auto-Tuner

EvalGrid never assumes a single hardcoded endpoint or context size:

1. On startup (and via `POST /llm/probe` or `POST /llm/config`), it probes `LLM_BASE_URL` (e.g. `http://10.210.8.154:8080/v1`) and `LLM_FALLBACK_BASE_URL` (e.g. local Ollama `http://127.0.0.1:11434/v1`).
2. It detects the serving backend (`vllm`, `llama.cpp`, `ollama`, or `openai-compatible`) and discovers the real context window from `/v1/models` (including `llama.cpp` nested `meta.n_ctx`) or Ollama `/api/show`.
3. In `LLM_TOKEN_MODE=unlimited` (default), it **omits** any artificial `max_tokens` cap so the active model can use its full capacity. In `auto` mode, it scales output cap dynamically from the detected context window.
4. It dynamically sizes `chunk_size`, `chunk_overlap` (~14% of chunk size), and `judge_batch_size` to fit the active model cleanly.
5. **Full Auditability:** Every single parameter change emits a structured `llm.adapted` log record containing `previous_value`, `new_value`, `reason`, `active_base_url`, and `active_model`, and persists it in the `llm_adaptations` table for display in the UI and Kibana.
