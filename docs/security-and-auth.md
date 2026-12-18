# Security and Authentication Guide

## Authentication and RBAC

- **Password Storage**: Salted `bcrypt` hashes stored in the `users` table (TimescaleDB or SQLite). Plaintext passwords are never logged or stored.
- **Session Tokens**: Signed `HS256` JWTs (`PyJWT`) with configurable expiry (`JWT_EXPIRE_MINUTES`, default 8 hours).
- **Roles**:
  - `admin`: Can mutate runtime LLM settings (`POST /llm/config`) and perform all evaluation/dataset/drift operations.
  - `viewer`: Can sign in to the dashboard, run evaluations, inspect A/B reports, browse golden datasets, and read telemetry logs.
- **Registration**: Self-registered accounts (`POST /auth/register`) always receive the least-privilege `viewer` role.

## Default Dev Credentials (Must Rotate in Production)

The local demo seeds two accounts from `.env`:
- `ADMIN_EMAIL` / `ADMIN_PASSWORD` (default `admin@evalgrid.local` / `EvalGridAdmin!2026`)
- `VIEWER_EMAIL` / `VIEWER_PASSWORD` (default `demo@evalgrid.local` / `EvalGridDemo!2026`)

Before exposing EvalGrid beyond localhost:
1. Replace `JWT_SECRET_KEY` with a random 64-character string.
2. Rotate `ADMIN_PASSWORD`, `VIEWER_PASSWORD`, `POSTGRES_PASSWORD`, `MINIO_SECRET_KEY`, and `GRAFANA_ADMIN_PASSWORD`.
3. Restrict `EVALGRID_CORS_ORIGINS` to your production frontend origin.
4. Put TLS termination (Caddy, nginx, or Kubernetes Ingress) in front of `:38000` and `:34200`.

## Container Hardening

- The multi-stage `Dockerfile` runs as non-root user `evalgrid` (UID `10001`).
- `.gitignore` excludes `.env`, `.env.*` (except `.env.example`), `docs/private/`, `docs/PRIVATE_*.md`, local SQLite DBs, and JSONL log files so credentials and private runbooks are never accidentally committed.
