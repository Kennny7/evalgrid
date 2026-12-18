# EvalGrid User Guide (Step-by-Step for Beginners)

This guide assumes zero prior experience with Python, `uv`, Docker, or command-line tools. Every single command is written out in **full** so you can copy and paste it directly into Windows PowerShell.

**Important rule about `uv run`:** Whenever a project uses `uv`, you must keep `uv run` at the start of every `evalgrid` command (unless you installed the standalone `evalgrid.exe` binary). This guide never drops the `uv run` prefix.

---

## 1. Open the Project Folder in PowerShell

1. Press the Windows key, type **PowerShell**, and press Enter.
2. Move into the EvalGrid folder:

```powershell
cd C:\Users\ACER\Desktop\Self-Projects\EvalGrid
```

---

## 2. Check That Required Tools Are Installed

Run these three commands one by one. If any prints an error, install that tool before continuing.

```powershell
# Check uv (manages Python and project packages automatically)
uv --version

# Check Node.js and npm (only needed if you run the web dashboard locally without Docker)
node --version
npm --version

# Check Docker (only needed for the full production stack with TimescaleDB, Milvus, Grafana, ELK)
docker --version
```

---

## 3. Fastest Demo: Run Locally Without Docker

Use this mode when you want to test or demonstrate EvalGrid in under 2 minutes without starting heavy databases.

### Step 3.1: Install Python packages

```powershell
uv sync --dev
```

This creates a private `.venv` folder inside `EvalGrid` and installs every needed Python package.

### Step 3.2: Create your configuration file (only if `.env` does not exist)

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

By default, `.env` runs in `EVALGRID_BACKEND_MODE=local`, which uses SQLite, an in-process background grading queue, local cosine vectors, and local disk snapshots. It also sets `LLM_TOKEN_MODE=unlimited` and automatically falls back from `10.210.8.154:8080/v1` to local Ollama (`127.0.0.1:11434/v1`) whenever the primary server is offline.

### Step 3.3: Download real public benchmark datasets and seed baseline metrics

```powershell
uv run evalgrid seed --force-download
```

This downloads real questions and answers from **SQuAD v1.1** and **TruthfulQA**, creates a structured **JSON Schema** suite, saves snapshots in `data/local_objects/`, and inserts healthy baseline scores so charts and drift monitoring work immediately.

### Step 3.4: Check system status and LLM auto-detection

```powershell
uv run evalgrid status
```

To inspect only the LLM endpoint probe and every dynamic change it made (active endpoint, model, detected context window, `unlimited` token mode, chunk size):

```powershell
uv run evalgrid probe-llm
```

### Step 3.5: Start the EvalGrid API server

```powershell
uv run evalgrid serve
```

Keep that PowerShell window open. Open a browser and go to:

- Interactive API Explorer (Swagger): `http://127.0.0.1:38000/docs`
- Health check: `http://127.0.0.1:38000/health`
- Prometheus metrics: `http://127.0.0.1:38000/metrics`

---

## 4. Basic Commands You Can Run in a Second PowerShell Window

Open a **new** PowerShell window, run `cd C:\Users\ACER\Desktop\Self-Projects\EvalGrid`, and try these full commands:

```powershell
# Print the EvalGrid version
uv run evalgrid version

# Score a single LLM answer across accuracy, faithfulness, relevance, latency, and cost
uv run evalgrid evaluate --prompt "Which team won Super Bowl 50?" --response "The Denver Broncos won Super Bowl 50 by defeating the Carolina Panthers 24-10." --context "The AFC champion Denver Broncos defeated the Carolina Panthers 24-10 to win Super Bowl 50." --expected "Denver Broncos"

# Run a pairwise A/B regression test comparing a noisy baseline vs a grounded prompt
uv run evalgrid ab-test --dataset-id ds-squad-rag --mode simulated --max-cases 8

# Run a REAL live A/B test comparing two local Ollama models (requires Ollama running)
uv run evalgrid ab-test --dataset-id ds-squad-rag --mode live_llm --variant-a qwen2.5:7b --variant-b llama3:8b --max-cases 4

# Generate synthetic golden test cases from low-scoring or edge-case logs
uv run evalgrid synthetic --max-cases 5 --no-llm

# Simulate degraded production traffic so you can see drift alerts trigger live
uv run evalgrid simulate-traffic --count 8

# Run a standalone drift check and print the JSON report
uv run evalgrid drift-check
```

---

## 5. Run the Angular Web Dashboard Locally (Optional Without Docker)

In another PowerShell window:

```powershell
cd C:\Users\ACER\Desktop\Self-Projects\EvalGrid\frontend
npm install
npm start
```

Open `http://localhost:4200` in your browser. It automatically proxies `/api` requests to `http://127.0.0.1:38000`.

Default demo sign-in accounts (change these in `.env` before sharing publicly):

- **Admin**: `admin@evalgrid.local` / `EvalGridAdmin!2026`
- **Viewer**: `demo@evalgrid.local` / `EvalGridDemo!2026`

---

## 6. Run the Production-Grade Docker Stack

Start **Docker Desktop** first and wait until it shows "Engine running".

### Core Scalable Stack

Includes TimescaleDB, PgBouncer, YugabyteDB, Redis Streams, MinIO, etcd, Milvus, EvalGrid API, standalone EvalGrid Worker, and Angular UI:

```powershell
cd C:\Users\ACER\Desktop\Self-Projects\EvalGrid
.\scripts\start-core.ps1
```

### Full Stack (Adds Prometheus, Grafana, Langfuse, and ELK)

```powershell
cd C:\Users\ACER\Desktop\Self-Projects\EvalGrid
.\scripts\start-full.ps1
```

### Stopping the Containers Safely

```powershell
cd C:\Users\ACER\Desktop\Self-Projects\EvalGrid
.\scripts\stop-stack.ps1
```

This stops containers without deleting saved database volumes.

---

## 7. Run Automated Code Checks and Tests

```powershell
# Lint Python source files
uv run ruff check src tests scripts

# Run automated unit and API tests
uv run pytest -v
```

---

## 8. Common Beginner Troubleshooting

- **"evalgrid is not recognized"**: Put `uv run ` in front of it, like `uv run evalgrid serve`.
- **"Docker Desktop engine is not running"**: Open the Docker Desktop app from the Start Menu and wait ~30 seconds until it is ready.
- **"Port 38000 is already in use"**: Check if another PowerShell window is already running `uv run evalgrid serve`, or change `EVALGRID_PORT` in `.env`.
- **"Primary LLM unreachable"**: This is expected if `10.210.8.154` is offline. EvalGrid automatically switches to local Ollama (`127.0.0.1:11434/v1`) and logs the switch under `llm.adapted`.
