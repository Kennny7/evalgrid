"""Production drift detector comparing sliding baseline vs recent evaluation windows."""

from __future__ import annotations

import math
from typing import Any

import httpx

from evalgrid.config import Settings
from evalgrid.logging_setup import log_event
from evalgrid.storage.database import DatabaseRepository
from evalgrid.telemetry import DRIFT_ALERTS


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    mu = sum(vals) / len(vals)
    if len(vals) < 2:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in vals) / (len(vals) - 1)
    return mu, math.sqrt(var)


def _z_score(base_mu: float, base_std: float, rec_mu: float, n_rec: int) -> float:
    denom = max(base_std / math.sqrt(max(n_rec, 1)), 0.01)
    return (rec_mu - base_mu) / denom


def evaluate_drift(
    settings: Settings,
    db: DatabaseRepository,
    persist_alerts: bool = True,
) -> dict[str, Any]:
    """Compare recent evaluation window against preceding baseline and trigger alerts on shift."""
    total_needed = settings.drift_baseline_window + settings.drift_recent_window
    recent_desc = db.list_evals(limit=max(total_needed, 60))
    # Filter out A/B synthetic comparisons so drift reflects production/demo traffic
    pool = [e for e in recent_desc if e.get("source") != "ab_test"]
    chronological = list(reversed(pool))

    min_required = max(6, settings.drift_recent_window + 3)
    if len(chronological) < min_required:
        return {
            "status": "insufficient_data",
            "sample_count": len(chronological),
            "min_required": min_required,
            "metrics": {},
            "new_alerts": [],
        }

    rec_w = min(settings.drift_recent_window, max(3, len(chronological) // 3))
    recent = chronological[-rec_w:]
    baseline = chronological[max(0, len(chronological) - rec_w - settings.drift_baseline_window) : -rec_w]

    metric_specs = [
        ("overall_score", "drop", settings.drift_accuracy_drop_warn, settings.drift_accuracy_drop_crit),
        ("faithfulness", "drop", settings.drift_accuracy_drop_warn, settings.drift_accuracy_drop_crit),
        ("answer_relevance", "drop", settings.drift_accuracy_drop_warn, settings.drift_accuracy_drop_crit),
        ("total_latency_ms", "spike_pct", settings.drift_latency_spike_pct_warn, settings.drift_latency_spike_pct_crit),
        ("ttft_ms", "spike_pct", settings.drift_latency_spike_pct_warn, settings.drift_latency_spike_pct_crit),
        ("estimated_cost_usd", "spike_pct", settings.drift_cost_spike_pct_warn, settings.drift_cost_spike_pct_warn * 2.0),
    ]

    metrics_report: dict[str, Any] = {}
    new_alerts: list[dict[str, Any]] = []
    overall_status = "healthy"

    for key, mode, warn_thr, crit_thr in metric_specs:
        b_vals = [float(x[key]) for x in baseline]
        r_vals = [float(x[key]) for x in recent]
        b_mu, b_std = _mean_std(b_vals)
        r_mu, _r_std = _mean_std(r_vals)
        delta = r_mu - b_mu
        pct = (delta / b_mu * 100.0) if abs(b_mu) > 1e-8 else 0.0
        z = _z_score(b_mu, b_std, r_mu, len(r_vals))

        severity = "OK"
        msg = ""
        if mode == "drop":
            drop = -delta
            if drop >= crit_thr:
                severity = "CRITICAL"
                msg = f"{key} dropped by {drop:.3f} ({abs(pct):.1f}%) from baseline {b_mu:.3f} to {r_mu:.3f}."
            elif drop >= warn_thr:
                severity = "WARNING"
                msg = f"{key} dropped by {drop:.3f} ({abs(pct):.1f}%) from baseline {b_mu:.3f} to {r_mu:.3f}."
        else:
            if pct >= crit_thr and b_mu > 0:
                severity = "CRITICAL"
                msg = f"{key} spiked by +{pct:.1f}% from baseline {b_mu:.4f} to {r_mu:.4f}."
            elif pct >= warn_thr and b_mu > 0:
                severity = "WARNING"
                msg = f"{key} spiked by +{pct:.1f}% from baseline {b_mu:.4f} to {r_mu:.4f}."

        metrics_report[key] = {
            "baseline_mean": round(b_mu, 5),
            "recent_mean": round(r_mu, 5),
            "delta": round(delta, 5),
            "pct_change": round(pct, 2),
            "z_score": round(z, 3),
            "severity": severity,
        }

        if severity in ("WARNING", "CRITICAL"):
            if severity == "CRITICAL" or overall_status != "critical":
                overall_status = "critical" if severity == "CRITICAL" else "warning"
            if persist_alerts:
                saved = db.save_drift_alert(
                    {
                        "metric": key,
                        "severity": severity,
                        "baseline_value": round(b_mu, 5),
                        "recent_value": round(r_mu, 5),
                        "delta": round(delta, 5),
                        "pct_change": round(pct, 2),
                        "z_score": round(z, 3),
                        "message": msg,
                    }
                )
                new_alerts.append(saved)
                DRIFT_ALERTS.labels(metric=key, severity=severity).inc()
                log_event(
                    "drift.alert_triggered",
                    level="WARNING" if severity == "WARNING" else "ERROR",
                    alert_id=saved["id"],
                    metric=key,
                    severity=severity,
                    baseline=round(b_mu, 5),
                    recent=round(r_mu, 5),
                    pct_change=round(pct, 2),
                    z_score=round(z, 3),
                )
                if settings.drift_webhook_url:
                    _send_webhook(settings.drift_webhook_url, saved)

    return {
        "status": overall_status,
        "baseline_window_size": len(baseline),
        "recent_window_size": len(recent),
        "metrics": metrics_report,
        "new_alerts": new_alerts,
    }


def _send_webhook(url: str, alert: dict[str, Any]) -> None:
    try:
        with httpx.Client(timeout=2.0) as client:
            client.post(url, json={"service": "evalgrid", "event": "drift.alert", "alert": alert})
    except Exception:
        pass
