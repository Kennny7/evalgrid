"""Pairwise A/B regression testing engine with exact sign test & bootstrap 95% CI."""

from __future__ import annotations

import json
import uuid
from typing import Any

import numpy as np
from scipy.stats import binomtest

from evalgrid.llm.adapter import DynamicLLMAdapter
from evalgrid.logging_setup import log_event
from evalgrid.scoring.pipeline import EvaluationPipeline
from evalgrid.storage.database import DatabaseRepository
from evalgrid.storage.object_store import ObjectStore
from evalgrid.telemetry import AB_RUNS


def _bootstrap_ci(deltas: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    if not deltas:
        return 0.0, 0.0
    arr = np.asarray(deltas, dtype=np.float64)
    if len(arr) == 1:
        v = float(arr[0])
        return round(v, 4), round(v, 4)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def _synthesize_candidate_output(case: dict[str, Any], variant_style: str) -> tuple[str, float, float]:
    """Deterministic simulation modes for fast zero-GPU A/B regression demonstrations."""
    expected = case.get("expected_answer", "").strip()
    contexts = case.get("contexts") or []
    schema = case.get("expected_schema")

    if variant_style == "grounded_concise":
        if schema:
            return expected, 95.0, 310.0
        # Include short factual grounding phrasing from expected answer & context
        if expected:
            return f"Based on the retrieved context, {expected}.", 110.0, 340.0
        return (contexts[0][:180] if contexts else "Insufficient context."), 115.0, 355.0

    if variant_style == "baseline_verbose_noisy":
        if schema:
            # Occasionally breaks JSON formatting with commentary to demonstrate schema regression detection
            try:
                parsed = json.loads(expected)
                if isinstance(parsed, dict) and len(case.get("id", "")) % 3 == 0:
                    return f"Sure! Here is the JSON output:\n{json.dumps(parsed)}\nHope this helps!", 240.0, 920.0
                return expected, 230.0, 860.0
            except Exception:
                return expected, 230.0, 860.0
        extra = " Furthermore, 42% of global teams reported a 99.7% boost in 2029."
        if hash(case.get("id", "")) % 2 == 0:
            return f"{expected}.{extra}", 245.0, 980.0
        return f"It might be {expected} or possibly another unrelated outcome.", 210.0, 840.0

    # Default balanced response
    return expected or (contexts[0][:160] if contexts else ""), 150.0, 520.0


def run_pairwise_ab_test(
    dataset_id: str,
    db: DatabaseRepository,
    pipeline: EvaluationPipeline,
    object_store: ObjectStore,
    llm: DynamicLLMAdapter,
    variant_a_name: str = "Variant A (Baseline Prompt)",
    variant_b_name: str = "Variant B (Grounded Prompt)",
    variant_a_model: str = "baseline_verbose_noisy",
    variant_b_model: str = "grounded_concise",
    variant_a_base_url: str | None = None,
    variant_b_base_url: str | None = None,
    variant_a_system_prompt: str = "Answer the question concisely.",
    variant_b_system_prompt: str = (
        "Answer ONLY using facts strictly present in the provided context. "
        "If JSON is requested, return pure valid JSON with no extra text."
    ),
    execution_mode: str = "simulated",  # "simulated" | "live_llm"
    max_cases: int = 12,
    tie_epsilon: float = 0.015,
) -> dict[str, Any]:
    """Run Variant A vs Variant B side-by-side over a golden dataset and emit win-rate report."""
    cases = db.list_cases(dataset_id, limit=max_cases)
    if not cases:
        raise ValueError(f"Dataset '{dataset_id}' has no golden cases.")

    a_wins = 0
    b_wins = 0
    ties = 0
    scores_a: list[float] = []
    scores_b: list[float] = []
    deltas: list[float] = []
    lat_a: list[float] = []
    lat_b: list[float] = []
    cost_a = 0.0
    cost_b = 0.0
    case_reports: list[dict[str, Any]] = []

    for case in cases:
        prompt = case["prompt"]
        contexts = case["contexts"]
        expected = case["expected_answer"]
        schema = case.get("expected_schema")
        keywords = case.get("required_keywords") or []
        ctx_text = "\n\n".join(contexts)

        if execution_mode == "live_llm":
            gen_a = llm.generate_with_metrics(
                system_prompt=variant_a_system_prompt,
                user_prompt=f"Context:\n{ctx_text}\n\nQuestion: {prompt}",
                model_override=variant_a_model,
                base_url_override=variant_a_base_url,
                stream=True,
            )
            gen_b = llm.generate_with_metrics(
                system_prompt=variant_b_system_prompt,
                user_prompt=f"Context:\n{ctx_text}\n\nQuestion: {prompt}",
                model_override=variant_b_model,
                base_url_override=variant_b_base_url,
                stream=True,
            )
            resp_a, ttft_a, total_a = gen_a.text, gen_a.ttft_ms, gen_a.total_latency_ms
            resp_b, ttft_b, total_b = gen_b.text, gen_b.ttft_ms, gen_b.total_latency_ms
            pt_a, ct_a = gen_a.prompt_tokens, gen_a.completion_tokens
            pt_b, ct_b = gen_b.prompt_tokens, gen_b.completion_tokens
        else:
            resp_a, ttft_a, total_a = _synthesize_candidate_output(case, variant_a_model)
            resp_b, ttft_b, total_b = _synthesize_candidate_output(case, variant_b_model)
            pt_a = ct_a = pt_b = ct_b = None

        eval_a = pipeline.run(
            {
                "source": "ab_test",
                "model_name": variant_a_model,
                "prompt_version": variant_a_name,
                "dataset_id": dataset_id,
                "case_id": case["id"],
                "prompt": prompt,
                "response": resp_a,
                "contexts": contexts,
                "expected_answer": expected,
                "expected_schema": schema,
                "required_keywords": keywords,
                "ttft_ms": ttft_a,
                "total_latency_ms": total_a,
                "prompt_tokens": pt_a,
                "completion_tokens": ct_a,
                "use_llm_judge": False,
                "persist": False,
            }
        )
        eval_b = pipeline.run(
            {
                "source": "ab_test",
                "model_name": variant_b_model,
                "prompt_version": variant_b_name,
                "dataset_id": dataset_id,
                "case_id": case["id"],
                "prompt": prompt,
                "response": resp_b,
                "contexts": contexts,
                "expected_answer": expected,
                "expected_schema": schema,
                "required_keywords": keywords,
                "ttft_ms": ttft_b,
                "total_latency_ms": total_b,
                "prompt_tokens": pt_b,
                "completion_tokens": ct_b,
                "use_llm_judge": False,
                "persist": False,
            }
        )

        sa = float(eval_a["overall_score"])
        sb = float(eval_b["overall_score"])
        diff = round(sb - sa, 4)
        scores_a.append(sa)
        scores_b.append(sb)
        deltas.append(diff)
        lat_a.append(float(eval_a["total_latency_ms"]))
        lat_b.append(float(eval_b["total_latency_ms"]))
        cost_a += float(eval_a["estimated_cost_usd"])
        cost_b += float(eval_b["estimated_cost_usd"])

        if diff > tie_epsilon:
            winner = "B"
            b_wins += 1
        elif diff < -tie_epsilon:
            winner = "A"
            a_wins += 1
        else:
            winner = "tie"
            ties += 1

        case_reports.append(
            {
                "case_id": case["id"],
                "prompt": prompt[:140],
                "score_a": sa,
                "score_b": sb,
                "delta": diff,
                "winner": winner,
                "faithfulness_a": eval_a["faithfulness"],
                "faithfulness_b": eval_b["faithfulness"],
                "latency_a_ms": eval_a["total_latency_ms"],
                "latency_b_ms": eval_b["total_latency_ms"],
                "response_a": resp_a[:220],
                "response_b": resp_b[:220],
            }
        )

    total = len(cases)
    non_ties = a_wins + b_wins
    if non_ties > 0:
        p_value = float(binomtest(b_wins, non_ties, p=0.5, alternative="two-sided").pvalue)
        win_rate = b_wins / non_ties
    else:
        p_value = 1.0
        win_rate = 0.5

    mean_a = round(sum(scores_a) / total, 4)
    mean_b = round(sum(scores_b) / total, 4)
    mean_delta = round(mean_b - mean_a, 4)
    ci_low, ci_high = _bootstrap_ci(deltas)
    significant = p_value < 0.05

    if mean_delta > 0.02 and (significant or b_wins >= a_wins + 2):
        recommendation = "PROMOTE_B"
    elif mean_delta < -0.02 and (significant or a_wins >= b_wins + 2):
        recommendation = "REGRESSION_BLOCKED"
    elif a_wins > b_wins:
        recommendation = "KEEP_A"
    else:
        recommendation = "INCONCLUSIVE"

    run_id = f"ab-{uuid.uuid4().hex[:10]}"
    full_summary = {
        "execution_mode": execution_mode,
        "avg_latency_a_ms": round(sum(lat_a) / total, 2),
        "avg_latency_b_ms": round(sum(lat_b) / total, 2),
        "total_cost_a_usd": round(cost_a, 6),
        "total_cost_b_usd": round(cost_b, 6),
        "variant_a_system_prompt": variant_a_system_prompt,
        "variant_b_system_prompt": variant_b_system_prompt,
        "case_reports": case_reports,
    }
    report_key = f"ab-reports/{run_id}.json"
    object_store.put_json(
        report_key,
        {
            "run_id": run_id,
            "dataset_id": dataset_id,
            "variant_a_name": variant_a_name,
            "variant_b_name": variant_b_name,
            "variant_a_model": variant_a_model,
            "variant_b_model": variant_b_model,
            "a_wins": a_wins,
            "b_wins": b_wins,
            "ties": ties,
            "b_win_rate": round(win_rate, 4),
            "mean_score_a": mean_a,
            "mean_score_b": mean_b,
            "mean_delta": mean_delta,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "p_value": round(p_value, 6),
            "recommendation": recommendation,
            **full_summary,
        },
    )

    saved = db.save_ab_run(
        {
            "id": run_id,
            "dataset_id": dataset_id,
            "variant_a_name": variant_a_name,
            "variant_b_name": variant_b_name,
            "variant_a_model": variant_a_model,
            "variant_b_model": variant_b_model,
            "total_cases": total,
            "a_wins": a_wins,
            "b_wins": b_wins,
            "ties": ties,
            "b_win_rate": round(win_rate, 4),
            "mean_score_a": mean_a,
            "mean_score_b": mean_b,
            "mean_delta": mean_delta,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "p_value": round(p_value, 6),
            "statistically_significant": significant,
            "recommendation": recommendation,
            "minio_report_key": report_key,
            "summary": full_summary,
        }
    )

    AB_RUNS.labels(recommendation=recommendation).inc()
    log_event(
        "ab.completed",
        run_id=run_id,
        dataset_id=dataset_id,
        execution_mode=execution_mode,
        variant_a=variant_a_model,
        variant_b=variant_b_model,
        b_win_rate=round(win_rate, 4),
        mean_delta=mean_delta,
        p_value=round(p_value, 6),
        recommendation=recommendation,
    )
    return saved
