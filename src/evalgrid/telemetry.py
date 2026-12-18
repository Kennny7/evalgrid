"""Prometheus metrics registry and optional Langfuse v2 trace wrapper."""

from __future__ import annotations

from typing import Any

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from evalgrid.config import Settings
from evalgrid.logging_setup import log_event

HTTP_REQUESTS = Counter(
    "evalgrid_http_requests_total",
    "Total HTTP requests handled by EvalGrid API",
    ["method", "path", "status"],
)
EVAL_REQUESTS = Counter(
    "evalgrid_eval_requests_total",
    "Total LLM evaluations executed",
    ["source", "model_name", "passed"],
)
EVAL_SCORE = Histogram(
    "evalgrid_eval_overall_score",
    "Distribution of composite evaluation scores (0.0-1.0)",
    ["model_name"],
    buckets=[0.1, 0.25, 0.4, 0.55, 0.65, 0.75, 0.85, 0.92, 1.0],
)
FAITHFULNESS_SCORE = Histogram(
    "evalgrid_eval_faithfulness",
    "Distribution of faithfulness scores",
    ["model_name"],
    buckets=[0.1, 0.25, 0.4, 0.55, 0.65, 0.75, 0.85, 0.92, 1.0],
)
TTFT_MS = Histogram(
    "evalgrid_llm_ttft_ms",
    "Time to first token in milliseconds",
    ["model_name"],
    buckets=[25, 50, 100, 200, 400, 800, 1500, 3000, 6000, 15000],
)
TOTAL_LATENCY_MS = Histogram(
    "evalgrid_llm_total_latency_ms",
    "Total LLM generation latency in milliseconds",
    ["model_name"],
    buckets=[50, 150, 300, 600, 1200, 2500, 5000, 10000, 30000, 60000],
)
TOKEN_COST_USD = Counter(
    "evalgrid_token_cost_usd_total",
    "Cumulative estimated LLM token cost in USD",
    ["model_name"],
)
DRIFT_ALERTS = Counter(
    "evalgrid_drift_alerts_total",
    "Total production drift alerts triggered",
    ["metric", "severity"],
)
STREAM_QUEUE_DEPTH = Gauge(
    "evalgrid_stream_queue_depth",
    "Current backlog depth in async live-traffic grading queue",
)
AB_RUNS = Counter(
    "evalgrid_ab_runs_total",
    "Total pairwise A/B regression test runs completed",
    ["recommendation"],
)
LLM_ADAPTATIONS = Counter(
    "evalgrid_llm_adaptations_total",
    "Total logged dynamic LLM auto-tuning changes",
    ["parameter"],
)


def metrics_payload() -> tuple[bytes, str]:
    """Return Prometheus scrape payload and content type."""
    return generate_latest(), CONTENT_TYPE_LATEST


class LangfuseTracer:
    """Thin optional wrapper around Langfuse v2 so tracing never blocks evaluation."""

    def __init__(self, settings: Settings) -> None:
        self.enabled = False
        self._client: Any = None
        if (
            settings.langfuse_enabled
            and settings.langfuse_public_key
            and settings.langfuse_secret_key
        ):
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
                self.enabled = True
                log_event("telemetry.langfuse_enabled", host=settings.langfuse_host)
            except Exception as exc:
                log_event("telemetry.langfuse_unavailable", level="WARNING", error=str(exc))

    def record_eval_trace(
        self,
        eval_id: str,
        prompt: str,
        response: str,
        model_name: str,
        scores: dict[str, float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not self.enabled or self._client is None:
            return
        try:
            trace = self._client.trace(
                id=eval_id,
                name="evalgrid.evaluate",
                input=prompt,
                output=response,
                metadata={"model_name": model_name, **(metadata or {})},
            )
            for name, val in scores.items():
                trace.score(name=name, value=float(val))
        except Exception as exc:
            log_event("telemetry.langfuse_trace_failed", level="WARNING", error=str(exc))
