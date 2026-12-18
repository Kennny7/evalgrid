# EvalGrid API Reference (v0.1.0)

Base URL (local or Docker core): `http://127.0.0.1:38000`
Interactive OpenAPI Explorer: `http://127.0.0.1:38000/docs`

---

## Endpoint Summary

| Group | Method | Path | Purpose |
|---|---|---|---|
| System | `GET` | `/health` | Lightweight liveness check, mode, active LLM model, queue depth |
| System | `GET` | `/ready` | Full subsystem connectivity snapshot |
| System | `GET` | `/metrics` | Prometheus metrics scrape endpoint |
| System | `GET` | `/integrations/status` | DB, cache, stream queue, Milvus, MinIO, embeddings, VeriLoop & SchemaPulse status |
| Observability | `GET` | `/logs` | Filterable structured JSON event ring buffer (`?event=&level=&limit=`) |
| Auth | `POST` | `/auth/login` | Issue HS256 JWT token |
| Auth | `POST` | `/auth/register` | Create viewer account |
| Auth | `GET` | `/auth/me` | Inspect authenticated JWT principal |
| Telemetry | `GET` | `/dashboard/summary` | KPI rollup and per-model breakdown |
| Telemetry | `GET` | `/timeseries` | Chronological score/latency/cost series |
| LLM Adapter | `GET` | `/llm/status` | Active profile and persisted `llm.adapted` history |
| LLM Adapter | `GET` | `/llm/models` | List reachable models across primary & fallback servers |
| LLM Adapter | `POST` | `/llm/probe` | Re-probe endpoints and log any auto-tuning changes |
| LLM Adapter | `POST` | `/llm/config` | **Admin only** runtime override for base URL, model, token mode, chunk size |
| Evaluation | `POST` | `/evaluate` | Score one response across deterministic and semantic dimensions |
| Evaluation | `POST` | `/evaluate/batch` | Score up to 100 responses in one request |
| Evaluation | `POST` | `/evaluate/live-generate` | Stream a live LLM response (measures real TTFT) and grade it |
| Evaluation | `GET` | `/evaluations` | List stored evaluations (`?source=&model_name=&passed=&limit=`) |
| Evaluation | `GET` | `/evaluations/{eval_id}` | Fetch single evaluation record |
| A/B Testing | `POST` | `/ab/run` | Run pairwise A/B regression test and emit statistical report |
| A/B Testing | `GET` | `/ab/runs` | List historical A/B runs |
| A/B Testing | `GET` | `/ab/runs/{run_id}/report` | Fetch full MinIO/disk JSON report |
| Datasets | `GET` | `/datasets` | List golden dataset suites |
| Datasets | `POST` | `/datasets` | Create new golden dataset suite |
| Datasets | `GET` | `/datasets/{id}/cases` | List golden test cases |
| Datasets | `POST` | `/datasets/{id}/cases` | Add & vector-index a golden case |
| Datasets | `POST` | `/datasets/seed` | Re-seed built-in & online benchmarks (`?force_download=true`) |
| Datasets | `POST` | `/datasets/synthetic/generate` | Generate deduplicated synthetic cases from edge-case logs |
| Drift & Streams | `POST` | `/telemetry/ingest` | Enqueue live production traffic asynchronously (`HTTP 202`) |
| Drift & Streams | `POST` | `/telemetry/simulate-drift` | Inject degraded wave for live drift demonstration |
| Drift & Streams | `GET` | `/telemetry/queue` | Queue/stream depth and throughput counters |
| Drift & Streams | `GET` | `/drift/status` | Live sliding-window comparison without persisting new alerts |
| Drift & Streams | `POST` | `/drift/check` | Execute drift check and persist alerts if thresholds exceeded |
| Drift & Streams | `GET` | `/drift/alerts` | List drift alerts (`?status=open`) |
| Drift & Streams | `POST` | `/drift/alerts/{alert_id}/acknowledge` | Mark an alert as acknowledged |

---

## Copy-Paste Examples (PowerShell)

```powershell
# 1. Score a response
$body = @{
  prompt = "Which NFL team won Super Bowl 50?"
  response = "The Denver Broncos won Super Bowl 50."
  contexts = @("The Denver Broncos defeated the Carolina Panthers 24-10 in Super Bowl 50.")
  expected_answer = "Denver Broncos"
  model_name = "Gemma-4-26B-A4B"
  ttft_ms = 110
  total_latency_ms = 360
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:38000/evaluate -ContentType "application/json" -Body $body

# 2. Enqueue live production traffic asynchronously (returns HTTP 202)
$traffic = @{
  prompt = "What is our SLA?"
  response = "99.95% monthly uptime."
  contexts = @("Target SLA is 99.95% monthly uptime.")
  model_name = "prod-llm-v1"
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:38000/telemetry/ingest -ContentType "application/json" -Body $traffic
```

## Copy-Paste Example (`curl`)

```bash
curl -s http://127.0.0.1:38000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"What adds hypertables to Postgres?","response":"TimescaleDB.","contexts":["TimescaleDB adds hypertables to PostgreSQL."],"expected_answer":"TimescaleDB"}'
```
