# EvalGrid Live Demo Playbook (8-10 Minutes)

Follow this exact script to give a clean, impressive live demonstration with real metrics, real downloaded data, and zero guesswork.

---

## Before Presenting (2 Minutes)

Open PowerShell in `C:\Users\ACER\Desktop\Self-Projects\EvalGrid`:

```powershell
# 1. Confirm dataset is seeded and check which LLM endpoint auto-tuner selected
uv run evalgrid status

# 2. Start the API server (leave running)
uv run evalgrid serve
```

In a second PowerShell window, start the Angular dashboard (or use `.\scripts\start-core.ps1` if Docker Desktop is running):

```powershell
cd C:\Users\ACER\Desktop\Self-Projects\EvalGrid\frontend
npm start
```

Open `http://localhost:4200` and sign in with **Use Admin Demo** (`admin@evalgrid.local` / `EvalGridAdmin!2026`).

---

## Demo Walkthrough

### Act 1: Overview & Dynamic LLM Adaptation (1 minute)

1. Point at the top-right pill: `LLM: online (...)` or `LLM: fallback (qwen2.5:7b)`.
2. Explain that even if the primary llama.cpp host (`10.210.8.154`) goes offline, EvalGrid automatically switches to Ollama, probes the model's real context window, applies `token_mode=unlimited`, and tunes chunking.
3. Open **LLM Tuner & Logs** and show the `llm.adapted` table proving every change is recorded with old value, new value, and reason.

### Act 2: Multi-Dimensional `/evaluate` Scoring (2 minutes)

1. Open **Evaluate Playground**.
2. Click **Score Provided Response** with the default grounded answer. Highlight **Exact Match**, **Token F1**, **Faithfulness**, **Answer Relevance**, **Context Precision/Recall**, **TTFT**, **Total Latency**, **USD Cost**, and green `[SUPPORTED]` claim verdicts.
3. Modify the response to add a hallucination: `"The Seattle Seahawks won 99-0 in 2044."` Click **Score Provided Response** again. Show how **Faithfulness drops** and `[UNSUPPORTED | ungrounded_number:99,0,2044]` catches it instantly.
4. *(Optional Live LLM)* Click **Generate & Score via Live LLM** to stream a real response and display measured streaming **TTFT** and tokens/sec.

### Act 3: Pairwise A/B Regression Gate (2 minutes)

1. Open **A/B Regression Lab**.
2. Leave mode on **Simulated (Fast Demo)** and click **Run Statistical A/B Test**.
3. Show the **win/tie/loss bar**, **B win rate**, **95% bootstrap confidence interval**, **exact sign test p-value**, and the **`PROMOTE_B`** recommendation badge.
4. *(Optional Real Model Showdown)* Switch mode to **Live LLM**, enter `qwen2.5:7b` for Variant A and `llama3:8b` for Variant B, set **Cases** to `3`, and run a live side-by-side benchmark!

### Act 4: Golden Datasets & Synthetic Edge-Case Generation (2 minutes)

1. Open **Golden Datasets**.
2. Show the three suites seeded from real public sources (**SQuAD v1.1**, **TruthfulQA**, and **Structured JSON Schema**).
3. Click **Generate Synthetic Edge Cases**. Show how the low-scoring hallucinated response from Act 2 is automatically promoted into a deduplicated regression test case in `ds-synthetic-edge-cases`!

### Act 5: Async Queue & Production Drift Alerting (2 minutes)

1. Open **Streams & Drift Alerts**.
2. Click **POST /telemetry/ingest (202)** to prove live traffic is queued asynchronously without blocking the caller.
3. Click **Simulate Production Drift Wave** to inject degraded high-latency responses.
4. Wait ~2 seconds and click **Refresh**. Point to the **CRITICAL** / **WARNING** badges, z-scores, latency spike percentage, and triggered alert rows. Click **Acknowledge** on one alert to show the operator workflow.
5. Finish by opening `http://127.0.0.1:38000/metrics` (Prometheus exposition format) and `http://127.0.0.1:38000/docs` (OpenAPI Swagger UI).
