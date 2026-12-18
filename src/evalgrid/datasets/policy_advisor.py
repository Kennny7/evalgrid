"""Downstream policy & failure-pattern advisor pushing EvalGrid signals to VeriLoop."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

import httpx

from evalgrid.config import Settings
from evalgrid.datasets.drift_monitor import evaluate_drift
from evalgrid.logging_setup import log_event
from evalgrid.storage.database import DatabaseRepository

_STOPWORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "what", "which", "who",
        "when", "where", "why", "how", "in", "on", "at", "to", "for", "of",
        "with", "by", "from", "and", "or", "if", "do", "does", "did", "show",
        "list", "give", "tell", "me", "about",
    }
)


def _extract_pattern_tokens(text: str, limit: int = 4) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS and len(w) > 1]
    if not words:
        words = re.findall(r"[a-z0-9]+", text.lower())
    return " ".join(words[:limit])


def build_downstream_policy(
    settings: Settings,
    db: DatabaseRepository,
    score_threshold: float = 0.78,
    max_patterns: int = 5,
) -> dict[str, Any]:
    """Compute recommended VeriLoop thresholds and failure-pattern rules from live EvalGrid telemetry."""
    drift = evaluate_drift(settings, db, persist_alerts=False)
    flagged = db.get_failed_or_edge_evals(threshold=score_threshold, limit=max_patterns * 3)
    summary = db.summary_stats()

    drift_status = str(drift.get("status", "healthy"))
    mean_faith = float(summary.get("mean_faithfulness", 1.0))
    mean_recall = float(summary.get("mean_context_recall", 1.0))

    entailment_threshold = 0.65
    contradiction_threshold = 0.50
    max_thinking_retries = 2
    short_query_vector_threshold = 0.25
    rationale: list[str] = []

    if drift_status == "critical":
        entailment_threshold = 0.78
        contradiction_threshold = 0.42
        max_thinking_retries = 3
        rationale.append("Critical production drift detected: tightened NLI entailment threshold to 0.78 and retries to 3.")
    elif drift_status == "warning" or flagged:
        entailment_threshold = 0.72
        contradiction_threshold = 0.45
        max_thinking_retries = 3
        rationale.append(
            f"Flagged {len(flagged)} low-scoring/edge evaluation(s) (drift={drift_status}): raised entailment threshold to 0.72."
        )
    elif mean_faith < 0.80:
        entailment_threshold = 0.70
        rationale.append(f"Mean faithfulness ({mean_faith:.2f}) < 0.80: nudged entailment threshold to 0.70.")

    if mean_recall < 0.75 or any(float(e.get("context_recall", 1.0)) < 0.60 for e in flagged):
        short_query_vector_threshold = 0.20
        rationale.append("Low context recall observed: widened short-query vector threshold to 0.20.")

    if not rationale:
        rationale.append("Baseline metrics are healthy; maintaining standard VeriLoop verification thresholds.")

    failure_patterns: list[dict[str, Any]] = []
    seen_patterns: set[str] = set()
    for ev in flagged:
        if len(failure_patterns) >= max_patterns:
            break
        prompt = str(ev.get("prompt") or "").strip()
        pattern = _extract_pattern_tokens(prompt, limit=4)
        if not pattern or pattern in seen_patterns:
            continue
        seen_patterns.add(pattern)

        details = ev.get("details") or {}
        verdicts = details.get("claim_verdicts") or []
        reasons = [str(v.get("reason")) for v in verdicts if not v.get("supported") and v.get("reason")]
        reason_label = reasons[0] if reasons else f"low_score:{ev.get('overall_score', 0.0)}"
        is_hallucination = any(
            r.startswith("ungrounded_number") or "contradiction" in r for r in reasons
        ) or float(ev.get("faithfulness", 1.0)) < 0.65

        expected = str(ev.get("expected_answer") or "").strip()
        hint_tokens = _extract_pattern_tokens(expected, limit=6) if expected else pattern
        failure_patterns.append(
            {
                "pattern": pattern,
                "rule_type": "correction" if is_hallucination else "disambiguation",
                "instruction": (
                    f"EvalGrid flagged edge case (score={ev.get('overall_score', 0):.2f}, "
                    f"reason={reason_label}). Strictly verify claims for '{pattern}' against retrieved DB rows."
                ),
                "rewrite_hint": hint_tokens,
                "source_eval_id": ev.get("id", ""),
                "observed_score": float(ev.get("overall_score", 0.0)),
                "failure_reason": reason_label,
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_service": "evalgrid",
        "drift_status": drift_status,
        "flagged_case_count": len(flagged),
        "thresholds": {
            "entailment_threshold": entailment_threshold,
            "contradiction_threshold": contradiction_threshold,
            "max_thinking_retries": max_thinking_retries,
            "short_query_vector_threshold": short_query_vector_threshold,
        },
        "failure_patterns": failure_patterns,
        "rationale": rationale,
    }


def push_policy_to_veriloop(
    settings: Settings,
    db: DatabaseRepository,
    score_threshold: float = 0.78,
    max_patterns: int = 5,
    threshold_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Push updated EvalGrid thresholds and edge-case failure patterns downstream to VeriLoop."""
    policy = build_downstream_policy(
        settings, db, score_threshold=score_threshold, max_patterns=max_patterns
    )
    if threshold_overrides:
        for k, v in threshold_overrides.items():
            if v is not None and k in policy["thresholds"]:
                policy["thresholds"][k] = v

    target_url = f"{settings.veriloop_base_url.rstrip('/')}/integrations/evalgrid/policy"
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.post(target_url, json=policy)
            resp.raise_for_status()
            veriloop_reply = resp.json()
        log_event(
            "integration.veriloop_policy_pushed",
            target_url=target_url,
            entailment_threshold=policy["thresholds"]["entailment_threshold"],
            patterns_count=len(policy["failure_patterns"]),
        )
        return {
            "pushed": True,
            "veriloop_reachable": True,
            "target_url": target_url,
            "policy": policy,
            "veriloop_response": veriloop_reply,
        }
    except Exception as exc:
        log_event(
            "integration.veriloop_unreachable",
            level="WARNING",
            target_url=target_url,
            error=str(exc),
        )
        return {
            "pushed": False,
            "veriloop_reachable": False,
            "target_url": target_url,
            "error": str(exc),
            "policy": policy,
        }
