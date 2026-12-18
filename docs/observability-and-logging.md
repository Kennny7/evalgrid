# Observability, Logs, and Dashboards Guide

EvalGrid records every decision, evaluation metric, drift trigger, and LLM auto-tuning adjustment as structured JSON.

---

## 1. Where Logs Live

- **Stdout**: One JSON object per line (`docker logs evalgrid-api` or terminal running `uv run evalgrid serve`).
- **Rotating/Append File**: `./logs/evalgrid.jsonl` (and `./logs/evalgrid-worker.jsonl` in Docker).
- **Live HTTP Ring Buffer**: `GET http://127.0.0.1:38000/logs?event=llm.adapted&limit=50`.
- **Angular Console**: Open the **LLM Tuner & Logs** tab to filter by event name or level (`INFO`, `WARNING`, `ERROR`).
- **ELK Stack (`--profile elk` or `full`)**: Logstash listens on HTTP `:35000` and Beats `:35044`, indexing into Elasticsearch (`evalgrid-logs-YYYY.MM.DD`) for Kibana (`http://localhost:35601`).

---

## 2. Key Structured Log Events

| Event Name | When It Fires | Key Fields |
|---|---|---|
| `llm.adapted` | Any automatic or admin change to endpoint, model, backend, context window, `max_tokens`, `chunk_size`, `chunk_overlap`, or `judge_batch_size` | `parameter`, `previous_value`, `new_value`, `reason`, `active_base_url`, `active_model` |
| `eval.completed` | Every scored evaluation from API, CLI, batch, or async stream worker | `eval_id`, `source`, `model_name`, `overall_score`, `faithfulness`, `ttft_ms`, `total_latency_ms`, `cost_usd`, `passed`, `judge_mode` |
| `ab.completed` | Pairwise A/B test completes | `run_id`, `dataset_id`, `variant_a`, `variant_b`, `b_win_rate`, `mean_delta`, `p_value`, `recommendation` |
| `dataset.downloaded` | Online public dataset download succeeds | `name`, `count`, `source` |
| `dataset.synthetic_generated` | Synthetic golden test cases extracted from flagged logs | `target_dataset_id`, `created_count`, `skipped_duplicates`, `minio_key` |
| `telemetry.ingested` | Async traffic accepted into queue (`HTTP 202`) | `message_id`, `model_name`, `queue_backend` |
| `drift.alert_triggered` | Sliding window detects accuracy drop or latency/cost spike | `alert_id`, `metric`, `severity`, `baseline`, `recent`, `pct_change`, `z_score` |
| `auth.login_succeeded` / `auth.login_failed` | Login audit events | `email`, `role` |

---

## 3. Prometheus Metrics (`http://127.0.0.1:38000/metrics`)

- `evalgrid_http_requests_total`
- `evalgrid_eval_requests_total`
- `evalgrid_eval_overall_score` (histogram)
- `evalgrid_eval_faithfulness` (histogram)
- `evalgrid_llm_ttft_ms` (histogram)
- `evalgrid_llm_total_latency_ms` (histogram)
- `evalgrid_token_cost_usd_total`
- `evalgrid_drift_alerts_total`
- `evalgrid_stream_queue_depth`
- `evalgrid_ab_runs_total`
- `evalgrid_llm_adaptations_total`

## 4. Grafana OSS Dashboard (`http://localhost:33001`)

When `--profile monitoring` or `--profile full` is active:
- Sign in with `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` (default `admin` / `evalgrid_grafana_pw`).
- Open **Dashboards -> EvalGrid -> EvalGrid - LLM Evaluation & Telemetry Overview**.
- Both **Prometheus** and **TimescaleDB** datasources are provisioned automatically.

## 5. Langfuse v2 Tracing (`http://localhost:33000`)

Set `LANGFUSE_ENABLED=true`, `LANGFUSE_PUBLIC_KEY`, and `LANGFUSE_SECRET_KEY` in `.env` after creating a project in Langfuse to trace evaluation prompts, responses, and scores side-by-side.
