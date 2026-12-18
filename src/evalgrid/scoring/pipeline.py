"""LangGraph stateful evaluation DAG orchestrating deterministic, semantic, and judge scoring."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from evalgrid.config import Settings
from evalgrid.llm.adapter import DynamicLLMAdapter
from evalgrid.logging_setup import log_event
from evalgrid.scoring.deterministic import score_deterministic
from evalgrid.scoring.semantic import score_semantic
from evalgrid.storage.database import DatabaseRepository
from evalgrid.storage.embeddings import EmbeddingService
from evalgrid.telemetry import (
    EVAL_REQUESTS,
    EVAL_SCORE,
    FAITHFULNESS_SCORE,
    TOKEN_COST_USD,
    TOTAL_LATENCY_MS,
    TTFT_MS,
    LangfuseTracer,
)


class EvalState(TypedDict, total=False):
    eval_id: str
    source: str
    model_name: str
    prompt_version: str
    dataset_id: str | None
    case_id: str | None
    prompt: str
    response: str
    contexts: list[str]
    expected_answer: str
    expected_schema: dict[str, Any] | None
    required_keywords: list[str]
    expect_json: bool
    ttft_ms: float
    total_latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    use_llm_judge: bool
    persist: bool
    created_at: str | None
    det: dict[str, Any]
    sem: dict[str, Any]
    overall_score: float
    passed: bool
    result: dict[str, Any]


class EvaluationPipeline:
    """Compiles and executes the EvalGrid LangGraph scoring pipeline."""

    def __init__(
        self,
        settings: Settings,
        db: DatabaseRepository,
        embeddings: EmbeddingService,
        llm: DynamicLLMAdapter,
        tracer: LangfuseTracer,
    ) -> None:
        self.settings = settings
        self.db = db
        self.embeddings = embeddings
        self.llm = llm
        self.tracer = tracer
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder = StateGraph(EvalState)
        builder.add_node("normalize", self._node_normalize)
        builder.add_node("deterministic", self._node_deterministic)
        builder.add_node("semantic", self._node_semantic)
        builder.add_node("aggregate", self._node_aggregate)
        builder.add_node("persist", self._node_persist)

        builder.set_entry_point("normalize")
        builder.add_edge("normalize", "deterministic")
        builder.add_edge("deterministic", "semantic")
        builder.add_edge("semantic", "aggregate")
        builder.add_edge("aggregate", "persist")
        builder.add_edge("persist", END)
        return builder.compile()

    def _node_normalize(self, state: EvalState) -> EvalState:
        return {
            "eval_id": state.get("eval_id") or f"ev-{uuid.uuid4().hex[:12]}",
            "prompt": str(state.get("prompt", "")).strip(),
            "response": str(state.get("response", "")).strip(),
            "contexts": [str(c).strip() for c in (state.get("contexts") or []) if str(c).strip()],
            "expected_answer": str(state.get("expected_answer", "")).strip(),
            "required_keywords": list(state.get("required_keywords") or []),
            "source": str(state.get("source") or "api"),
            "model_name": str(state.get("model_name") or self.llm.profile.active_model or "unknown"),
            "prompt_version": str(state.get("prompt_version") or "v1"),
            "ttft_ms": float(state.get("ttft_ms") or 0.0),
            "total_latency_ms": float(state.get("total_latency_ms") or 0.0),
            "persist": bool(state.get("persist", True)),
            "use_llm_judge": bool(state.get("use_llm_judge", False)),
        }

    def _node_deterministic(self, state: EvalState) -> EvalState:
        det = score_deterministic(
            prompt=state["prompt"],
            response=state["response"],
            expected_answer=state["expected_answer"],
            expected_schema=state.get("expected_schema"),
            required_keywords=state["required_keywords"],
            expect_json=bool(state.get("expect_json", False)),
            model_name=state["model_name"],
            ttft_ms=state["ttft_ms"],
            total_latency_ms=state["total_latency_ms"],
            prompt_tokens=state.get("prompt_tokens"),
            completion_tokens=state.get("completion_tokens"),
            settings=self.settings,
        )
        return {"det": det}

    def _node_semantic(self, state: EvalState) -> EvalState:
        sem = score_semantic(
            prompt=state["prompt"],
            response=state["response"],
            contexts=state["contexts"],
            expected_answer=state["expected_answer"],
            embeddings=self.embeddings,
            llm=self.llm,
            use_llm_judge=(state["use_llm_judge"] and self.settings.enable_llm_judge),
        )
        return {"sem": sem}

    def _node_aggregate(self, state: EvalState) -> EvalState:
        det = state["det"]
        sem = state["sem"]
        s = self.settings
        weight_sum = (
            s.weight_deterministic
            + s.weight_faithfulness
            + s.weight_answer_relevance
            + s.weight_context_precision
            + s.weight_context_recall
        ) or 1.0

        overall = (
            s.weight_deterministic * det["deterministic_score"]
            + s.weight_faithfulness * sem["faithfulness"]
            + s.weight_answer_relevance * sem["answer_relevance"]
            + s.weight_context_precision * sem["context_precision"]
            + s.weight_context_recall * sem["context_recall"]
        ) / weight_sum

        # Hard gate: invalid JSON/schema caps score so broken structured outputs fail regression gates
        if det["schema_valid"] == 0.0 or det["json_valid"] == 0.0:
            overall = min(overall, 0.45)

        overall = round(max(0.0, min(1.0, overall)), 4)
        passed = overall >= s.pass_score_threshold and det["schema_valid"] != 0.0 and det["json_valid"] != 0.0

        result = {
            "id": state["eval_id"],
            "created_at": state.get("created_at") or datetime.now(timezone.utc).isoformat(),
            "source": state["source"],
            "model_name": state["model_name"],
            "prompt_version": state["prompt_version"],
            "dataset_id": state.get("dataset_id"),
            "case_id": state.get("case_id"),
            "prompt": state["prompt"],
            "response": state["response"],
            "contexts": state["contexts"],
            "expected_answer": state["expected_answer"],
            "exact_match": det["exact_match"],
            "token_f1": det["token_f1"],
            "json_valid": det["json_valid"],
            "schema_valid": det["schema_valid"],
            "ttft_ms": det["ttft_ms"],
            "total_latency_ms": det["total_latency_ms"],
            "prompt_tokens": det["prompt_tokens"],
            "completion_tokens": det["completion_tokens"],
            "estimated_cost_usd": det["estimated_cost_usd"],
            "faithfulness": sem["faithfulness"],
            "answer_relevance": sem["answer_relevance"],
            "context_precision": sem["context_precision"],
            "context_recall": sem["context_recall"],
            "overall_score": overall,
            "passed": passed,
            "judge_mode": sem["judge_mode"],
            "details": {
                "deterministic_score": det["deterministic_score"],
                "keyword_coverage": det["keyword_coverage"],
                "schema_message": det["schema_message"],
                "tokens_per_second": det["tokens_per_second"],
                "claim_verdicts": sem["claim_verdicts"],
                "judge_rationale": sem["judge_rationale"],
                "judge_model": sem["judge_model"],
                "pass_threshold": s.pass_score_threshold,
            },
        }
        return {"overall_score": overall, "passed": passed, "result": result}

    def _node_persist(self, state: EvalState) -> EvalState:
        result = state["result"]
        if state.get("persist", True):
            saved = self.db.save_eval_result(result)
            result = saved

        EVAL_REQUESTS.labels(
            source=result["source"],
            model_name=result["model_name"],
            passed=str(result["passed"]).lower(),
        ).inc()
        EVAL_SCORE.labels(model_name=result["model_name"]).observe(result["overall_score"])
        FAITHFULNESS_SCORE.labels(model_name=result["model_name"]).observe(result["faithfulness"])
        if result["ttft_ms"] > 0:
            TTFT_MS.labels(model_name=result["model_name"]).observe(result["ttft_ms"])
        if result["total_latency_ms"] > 0:
            TOTAL_LATENCY_MS.labels(model_name=result["model_name"]).observe(result["total_latency_ms"])
        if result["estimated_cost_usd"] > 0:
            TOKEN_COST_USD.labels(model_name=result["model_name"]).inc(result["estimated_cost_usd"])

        self.tracer.record_eval_trace(
            eval_id=result["id"],
            prompt=result["prompt"],
            response=result["response"],
            model_name=result["model_name"],
            scores={
                "overall_score": result["overall_score"],
                "faithfulness": result["faithfulness"],
                "answer_relevance": result["answer_relevance"],
                "context_precision": result["context_precision"],
                "context_recall": result["context_recall"],
            },
            metadata={"source": result["source"], "passed": result["passed"]},
        )

        log_event(
            "eval.completed",
            eval_id=result["id"],
            source=result["source"],
            model_name=result["model_name"],
            overall_score=result["overall_score"],
            faithfulness=result["faithfulness"],
            answer_relevance=result["answer_relevance"],
            ttft_ms=result["ttft_ms"],
            total_latency_ms=result["total_latency_ms"],
            cost_usd=result["estimated_cost_usd"],
            passed=result["passed"],
            judge_mode=result["judge_mode"],
        )
        return {"result": result}

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        out = self.graph.invoke(payload)
        return dict(out["result"])
