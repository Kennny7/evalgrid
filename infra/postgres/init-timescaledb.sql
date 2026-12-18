-- EvalGrid TimescaleDB / PostgreSQL 16 initialization schema (v0.1.0)
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'viewer',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS golden_datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    domain TEXT NOT NULL DEFAULT 'general',
    version TEXT NOT NULL DEFAULT 'v1',
    source TEXT NOT NULL DEFAULT 'curated',
    minio_key TEXT NOT NULL DEFAULT '',
    case_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS golden_cases (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES golden_datasets(id) ON DELETE CASCADE,
    prompt TEXT NOT NULL,
    contexts_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    expected_answer TEXT NOT NULL DEFAULT '',
    expected_schema_json JSONB,
    required_keywords_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    tags_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_type TEXT NOT NULL DEFAULT 'public_dataset',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS eval_results (
    id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source TEXT NOT NULL DEFAULT 'api',
    model_name TEXT NOT NULL DEFAULT 'unknown',
    prompt_version TEXT NOT NULL DEFAULT 'v1',
    dataset_id TEXT,
    case_id TEXT,
    prompt TEXT NOT NULL,
    response TEXT NOT NULL,
    contexts_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    expected_answer TEXT NOT NULL DEFAULT '',
    exact_match DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    token_f1 DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    json_valid DOUBLE PRECISION,
    schema_valid DOUBLE PRECISION,
    ttft_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    total_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    faithfulness DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    answer_relevance DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    context_precision DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    context_recall DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    overall_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    passed BOOLEAN NOT NULL DEFAULT FALSE,
    judge_mode TEXT NOT NULL DEFAULT 'hybrid_embedding_nli',
    details_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (id, created_at)
);

SELECT create_hypertable('eval_results', 'created_at', if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS idx_eval_results_model_time ON eval_results (model_name, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_eval_results_source_time ON eval_results (source, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_eval_results_passed ON eval_results (passed, created_at DESC);

CREATE TABLE IF NOT EXISTS ab_runs (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    variant_a_name TEXT NOT NULL,
    variant_b_name TEXT NOT NULL,
    variant_a_model TEXT NOT NULL,
    variant_b_model TEXT NOT NULL,
    total_cases INTEGER NOT NULL DEFAULT 0,
    a_wins INTEGER NOT NULL DEFAULT 0,
    b_wins INTEGER NOT NULL DEFAULT 0,
    ties INTEGER NOT NULL DEFAULT 0,
    b_win_rate DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mean_score_a DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mean_score_b DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mean_delta DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    ci_low DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    ci_high DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    p_value DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    statistically_significant BOOLEAN NOT NULL DEFAULT FALSE,
    recommendation TEXT NOT NULL DEFAULT 'INCONCLUSIVE',
    minio_report_key TEXT NOT NULL DEFAULT '',
    summary_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS drift_alerts (
    id TEXT PRIMARY KEY,
    metric TEXT NOT NULL,
    severity TEXT NOT NULL,
    baseline_value DOUBLE PRECISION NOT NULL,
    recent_value DOUBLE PRECISION NOT NULL,
    delta DOUBLE PRECISION NOT NULL,
    pct_change DOUBLE PRECISION NOT NULL,
    z_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    message TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    acknowledged_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS llm_adaptations (
    id TEXT PRIMARY KEY,
    parameter TEXT NOT NULL,
    previous_value TEXT NOT NULL,
    new_value TEXT NOT NULL,
    reason TEXT NOT NULL,
    active_base_url TEXT NOT NULL DEFAULT '',
    active_model TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
