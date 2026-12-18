-- EvalGrid YugabyteDB distributed YSQL audit archive schema (v0.1.0)
CREATE TABLE IF NOT EXISTS eval_audit_archive (
    eval_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    source TEXT NOT NULL,
    overall_score DOUBLE PRECISION NOT NULL,
    faithfulness DOUBLE PRECISION NOT NULL,
    answer_relevance DOUBLE PRECISION NOT NULL,
    total_latency_ms DOUBLE PRECISION NOT NULL,
    estimated_cost_usd DOUBLE PRECISION NOT NULL,
    passed BOOLEAN NOT NULL,
    judge_mode TEXT NOT NULL,
    archived_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ab_promotion_ledger (
    run_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    variant_a_name TEXT NOT NULL,
    variant_b_name TEXT NOT NULL,
    b_win_rate DOUBLE PRECISION NOT NULL,
    mean_delta DOUBLE PRECISION NOT NULL,
    p_value DOUBLE PRECISION NOT NULL,
    recommendation TEXT NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
