# Deployment and Scaling Guide

## Docker Compose Profiles

| Profile | Command | Services Started | Approx. RAM |
|---|---|---|---|
| **Local (no Docker)** | `uv run evalgrid serve` | API + in-process worker + SQLite + local disk/cosine | ~250 MB |
| **Core (`default`)** | `docker compose up -d --build` | TimescaleDB, PgBouncer, YugabyteDB, Redis Streams, MinIO, etcd, Milvus, API, Worker, Angular UI | ~4.5 - 6 GB |
| **Monitoring** | `docker compose --profile monitoring up -d` | Core + Prometheus + Grafana OSS (pre-provisioned dashboard) | +0.6 GB |
| **Langfuse** | `docker compose --profile langfuse up -d` | Core + Langfuse v2 + Langfuse Postgres | +0.8 GB |
| **ELK** | `docker compose --profile elk up -d` | Core + Elasticsearch + Logstash + Kibana | +2.2 GB |
| **Full CPU** | `docker compose --profile full up -d --build` | Core + Monitoring + Langfuse + ELK | ~8 - 9.5 GB |
| **GPU Inference** | `docker compose --profile gpu up -d` | Adds self-hosted vLLM (`:38088`) - requires NVIDIA Container Toolkit | GPU VRAM |

---

## Horizontal Scaling of Async Grading Workers

Because live traffic enters via **Redis Streams** (`evalgrid:live_traffic`) using consumer group `evalgrid-graders`, you can scale background evaluation throughput linearly without touching the API layer:

```powershell
docker compose up -d --scale evalgrid-worker=4
```

Each worker pulls distinct stream messages via `XREADGROUP`, runs the LangGraph scoring DAG, commits time-series rows through **PgBouncer (`:36432`)**, and acknowledges (`XACK`) completed messages.

---

## TimescaleDB Growth & Retention Recommendations

For sustained production traffic, enable compression and retention policies in TimescaleDB (`:35432`):

```sql
ALTER TABLE eval_results SET (
  timescaledb.compress,
  timescaledb.compress_segmentby = 'model_name, source'
);
SELECT add_compression_policy('eval_results', INTERVAL '7 days');
SELECT add_retention_policy('eval_results', INTERVAL '90 days');
```

## Connecting Logstash Shipping in Docker

Uncomment or set `DOCKER_LOGSTASH_URL=http://logstash:5000` in `.env` before launching `docker compose --profile full up -d --build` so every JSON log event is streamed directly into Elasticsearch and searchable in Kibana (`http://localhost:35601`).
