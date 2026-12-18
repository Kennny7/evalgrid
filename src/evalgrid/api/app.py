"""EvalGrid FastAPI Control Plane & Telemetry REST API (v0.1.0)."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from evalgrid import __version__
from evalgrid.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    require_admin,
    verify_password,
)
from evalgrid.config import Settings, get_settings
from evalgrid.datasets.drift_monitor import evaluate_drift
from evalgrid.datasets.policy_advisor import build_downstream_policy, push_policy_to_veriloop
from evalgrid.datasets.public_loader import seed_all_demo_data
from evalgrid.datasets.synthetic_generator import generate_synthetic_cases
from evalgrid.logging_setup import get_recent_logs, log_event
from evalgrid.runtime import EvalGridRuntime, build_runtime
from evalgrid.scoring.pairwise import run_pairwise_ab_test
from evalgrid.telemetry import HTTP_REQUESTS, metrics_payload


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3)
    password: str = Field(..., min_length=4)


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5)
    full_name: str = Field(..., min_length=2)
    password: str = Field(..., min_length=8)


class EvaluateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    response: str = Field(..., min_length=1)
    contexts: list[str] = Field(default_factory=list)
    expected_answer: str = ""
    expected_schema: dict[str, Any] | None = None
    required_keywords: list[str] = Field(default_factory=list)
    expect_json: bool = False
    model_name: str = "Gemma-4-26B-A4B"
    prompt_version: str = "v1"
    source: str = "api"
    dataset_id: str | None = None
    case_id: str | None = None
    ttft_ms: float = 0.0
    total_latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    use_llm_judge: bool = False


class BatchEvaluateRequest(BaseModel):
    items: list[EvaluateRequest] = Field(..., min_length=1, max_length=100)


class LiveGenerateEvalRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    contexts: list[str] = Field(default_factory=list)
    expected_answer: str = ""
    expected_schema: dict[str, Any] | None = None
    required_keywords: list[str] = Field(default_factory=list)
    system_prompt: str = (
        "Answer accurately using ONLY the provided context when given. Be concise and truthful."
    )
    model_override: str | None = None
    base_url_override: str | None = None
    use_llm_judge: bool = False
    stream: bool = True


class ABRunRequest(BaseModel):
    dataset_id: str = "ds-squad-rag"
    variant_a_name: str = "Variant A (Baseline)"
    variant_b_name: str = "Variant B (Grounded)"
    variant_a_model: str = "baseline_verbose_noisy"
    variant_b_model: str = "grounded_concise"
    variant_a_base_url: str | None = None
    variant_b_base_url: str | None = None
    variant_a_system_prompt: str = "Answer the question clearly."
    variant_b_system_prompt: str = (
        "Answer ONLY using facts strictly present in the provided context. "
        "If JSON is requested, emit valid JSON only."
    )
    execution_mode: str = Field(default="simulated")  # "simulated" | "live_llm"
    max_cases: int = Field(default=8, ge=2, le=50)


class CreateDatasetRequest(BaseModel):
    id: str = Field(..., min_length=3, max_length=80)
    name: str = Field(..., min_length=3, max_length=120)
    description: str = ""
    domain: str = "general"


class CreateGoldenCaseRequest(BaseModel):
    prompt: str = Field(..., min_length=2)
    contexts: list[str] = Field(default_factory=list)
    expected_answer: str = ""
    expected_schema: dict[str, Any] | None = None
    required_keywords: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class SyntheticGenRequest(BaseModel):
    target_dataset_id: str = "ds-synthetic-edge-cases"
    max_cases: int = Field(default=5, ge=1, le=25)
    score_threshold: float = Field(default=0.78, ge=0.1, le=1.0)
    use_llm: bool = True


class TrafficIngestRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    response: str = Field(..., min_length=1)
    contexts: list[str] = Field(default_factory=list)
    expected_answer: str = ""
    model_name: str = "prod-llm"
    prompt_version: str = "v1.0-prod"
    source: str = "live_stream"
    trace_id: str | None = None
    tenant_id: str | None = None
    grounding_score: float | None = None
    iterations: int | None = None
    veriloop_status: str | None = None
    ttft_ms: float = 110.0
    total_latency_ms: float = 420.0
    use_llm_judge: bool = False


class PushPolicyRequest(BaseModel):
    score_threshold: float = Field(default=0.78, ge=0.1, le=1.0)
    max_patterns: int = Field(default=5, ge=1, le=20)
    entailment_threshold: float | None = Field(default=None, ge=0.1, le=0.99)
    contradiction_threshold: float | None = Field(default=None, ge=0.1, le=0.99)
    max_thinking_retries: int | None = Field(default=None, ge=0, le=5)
    short_query_vector_threshold: float | None = Field(default=None, ge=0.05, le=0.9)


class DriftSimulateRequest(BaseModel):
    count: int = Field(default=10, ge=3, le=30)
    model_name: str = "prod-llm-v2-regressed"
    latency_multiplier: float = Field(default=2.8, ge=1.0, le=10.0)


class LLMConfigRequest(BaseModel):
    base_url: str | None = None
    model: str | None = None
    token_mode: str | None = None
    max_tokens: int | None = None
    context_window: int | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None


def create_app(runtime: EvalGridRuntime | None = None) -> FastAPI:
    settings: Settings = runtime.settings if runtime else get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if runtime is not None:
            app.state.rt = runtime
        else:
            rt = build_runtime(settings=settings, auto_seed=True, probe_llm=True)
            rt.start_in_process_worker()
            app.state.rt = rt
        yield
        app.state.rt.stop_in_process_worker()
        log_event("runtime.shutdown", version=__version__)

    app = FastAPI(
        title="EvalGrid API",
        description=(
            "Automated LLM Evaluation & Telemetry Engine (v0.1.0). "
            "Scores LLM outputs across deterministic, semantic/grounding, latency, and cost metrics; "
            "runs statistical pairwise A/B regression tests; manages synthetic golden datasets; "
            "consumes live production traffic asynchronously via Redis Streams; and triggers drift alerts."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    if runtime is not None:
        app.state.rt = runtime

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def _telemetry_middleware(request: Request, call_next: Any) -> Response:
        start = time.perf_counter()
        response: Response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        HTTP_REQUESTS.labels(
            method=request.method,
            path=request.url.path,
            status=str(response.status_code),
        ).inc()
        response.headers["X-EvalGrid-Latency-Ms"] = str(elapsed_ms)
        return response

    def _rt(request: Request) -> EvalGridRuntime:
        return request.app.state.rt

    # --- Health & Metrics ---
    @app.get("/health", tags=["System"])
    def health(request: Request) -> dict[str, Any]:
        rt = _rt(request)
        return {
            "status": "ok",
            "service": "evalgrid",
            "version": __version__,
            "mode": rt.settings.evalgrid_backend_mode,
            "llm_status": rt.llm.profile.status,
            "active_model": rt.llm.profile.active_model,
            "queue_depth": rt.queue.depth(),
        }

    @app.get("/ready", tags=["System"])
    def ready(request: Request) -> dict[str, Any]:
        rt = _rt(request)
        return {"ready": True, "integrations": rt.integrations_status()}

    @app.get("/metrics", tags=["System"])
    def metrics() -> Response:
        payload, ctype = metrics_payload()
        return Response(content=payload, media_type=ctype)

    @app.get("/integrations/status", tags=["System"])
    def integrations(request: Request) -> dict[str, Any]:
        return _rt(request).integrations_status()

    @app.get("/logs", tags=["Observability"])
    def logs(
        limit: int = Query(default=100, ge=1, le=500),
        event: str | None = Query(default=None),
        level: str | None = Query(default=None),
    ) -> dict[str, Any]:
        items = get_recent_logs(limit=limit, event_filter=event, level_filter=level)
        return {"count": len(items), "items": items}

    # --- Auth & RBAC ---
    @app.post("/auth/login", tags=["Auth"])
    def login(body: LoginRequest, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        user = rt.db.get_user_by_email(body.email)
        if not user or not verify_password(body.password, user["password_hash"]):
            log_event("auth.login_failed", level="WARNING", email=body.email)
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")
        token = create_access_token(
            subject=user["id"],
            email=user["email"],
            role=user["role"],
            full_name=user["full_name"],
            settings=rt.settings,
        )
        log_event("auth.login_succeeded", email=user["email"], role=user["role"])
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": {
                "id": user["id"],
                "email": user["email"],
                "full_name": user["full_name"],
                "role": user["role"],
            },
        }

    @app.post("/auth/register", tags=["Auth"], status_code=status.HTTP_201_CREATED)
    def register(body: RegisterRequest, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        if rt.db.get_user_by_email(body.email):
            raise HTTPException(status_code=409, detail="An account with this email already exists.")
        user = rt.db.create_user(
            email=body.email,
            full_name=body.full_name,
            password_hash=hash_password(body.password),
            role="viewer",
        )
        token = create_access_token(
            subject=user["id"],
            email=user["email"],
            role=user["role"],
            full_name=user["full_name"],
            settings=rt.settings,
        )
        log_event("auth.registered", email=user["email"])
        return {"access_token": token, "token_type": "bearer", "user": user}

    @app.get("/auth/me", tags=["Auth"])
    def me(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        return {"user": user}

    # --- Dashboard & Time-Series ---
    @app.get("/dashboard/summary", tags=["Telemetry"])
    def dashboard_summary(request: Request) -> dict[str, Any]:
        rt = _rt(request)
        cached = rt.cache.get("dashboard:summary")
        if cached is not None:
            return cached
        summary = rt.db.summary_stats()
        summary["queue_depth"] = rt.queue.depth()
        summary["llm_profile"] = rt.llm.profile.to_dict()
        rt.cache.set("dashboard:summary", summary, ttl_seconds=10)
        return summary

    @app.get("/timeseries", tags=["Telemetry"])
    def timeseries(
        request: Request,
        bucket_minutes: int = Query(default=1, ge=1, le=60),
        max_points: int = Query(default=35, ge=5, le=100),
    ) -> dict[str, Any]:
        points = _rt(request).db.timeseries(bucket_minutes=bucket_minutes, max_points=max_points)
        return {"count": len(points), "points": points}

    # --- Dynamic LLM Auto-Tuner ---
    @app.get("/llm/status", tags=["LLM Adapter"])
    def llm_status(request: Request) -> dict[str, Any]:
        rt = _rt(request)
        return {
            "profile": rt.llm.profile.to_dict(),
            "persisted_adaptations": rt.db.list_adaptations(limit=30),
        }

    @app.get("/llm/models", tags=["LLM Adapter"])
    def llm_models(request: Request) -> dict[str, Any]:
        models = _rt(request).llm.list_all_models()
        return {"count": len(models), "models": models}

    @app.post("/llm/probe", tags=["LLM Adapter"])
    def llm_probe(request: Request) -> dict[str, Any]:
        prof = _rt(request).llm.probe(force=True, probe_timeout=2.5)
        return {"profile": prof.to_dict()}

    @app.post("/llm/config", tags=["LLM Adapter"])
    def llm_config(
        body: LLMConfigRequest,
        request: Request,
        _admin: dict[str, Any] = Depends(require_admin),
    ) -> dict[str, Any]:
        rt = _rt(request)
        prof = rt.llm.override_config(
            base_url=body.base_url,
            model=body.model,
            token_mode=body.token_mode,
            max_tokens=body.max_tokens,
            context_window=body.context_window,
            chunk_size=body.chunk_size,
            chunk_overlap=body.chunk_overlap,
        )
        rt.cache.invalidate_prefix("dashboard:")
        return {"profile": prof.to_dict()}

    # --- Pillar 1: Core Multi-Dimensional Evaluation ---
    @app.post("/evaluate", tags=["Evaluation"])
    def evaluate(body: EvaluateRequest, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        result = rt.pipeline.run({**body.model_dump(), "persist": True})
        rt.cache.invalidate_prefix("dashboard:")
        return result

    @app.post("/evaluate/batch", tags=["Evaluation"])
    def evaluate_batch(body: BatchEvaluateRequest, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        results = [rt.pipeline.run({**item.model_dump(), "persist": True}) for item in body.items]
        rt.cache.invalidate_prefix("dashboard:")
        avg = round(sum(r["overall_score"] for r in results) / len(results), 4)
        return {
            "count": len(results),
            "mean_overall_score": avg,
            "pass_rate": round(sum(1 for r in results if r["passed"]) / len(results), 4),
            "results": results,
        }

    @app.post("/evaluate/live-generate", tags=["Evaluation"])
    def evaluate_live_generate(body: LiveGenerateEvalRequest, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        ctx_text = "\n\n".join(body.contexts)
        user_msg = f"Context:\n{ctx_text}\n\nQuestion: {body.prompt}" if ctx_text else body.prompt
        gen = rt.llm.generate_with_metrics(
            system_prompt=body.system_prompt,
            user_prompt=user_msg,
            model_override=body.model_override,
            base_url_override=body.base_url_override,
            stream=body.stream,
        )
        if gen.error or not gen.text:
            raise HTTPException(
                status_code=503,
                detail=f"Live LLM generation failed: {gen.error or 'empty response'}",
            )
        scored = rt.pipeline.run(
            {
                "source": "live_generate",
                "model_name": gen.model_used,
                "prompt_version": "live-playground",
                "prompt": body.prompt,
                "response": gen.text,
                "contexts": body.contexts,
                "expected_answer": body.expected_answer,
                "expected_schema": body.expected_schema,
                "required_keywords": body.required_keywords,
                "ttft_ms": gen.ttft_ms,
                "total_latency_ms": gen.total_latency_ms,
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
                "use_llm_judge": body.use_llm_judge,
                "persist": True,
            }
        )
        rt.cache.invalidate_prefix("dashboard:")
        return {
            "generation": {
                "model_used": gen.model_used,
                "base_url": gen.base_url,
                "backend": gen.backend,
                "tokens_per_second": gen.tokens_per_second,
                "streamed": gen.streamed,
            },
            "evaluation": scored,
        }

    @app.get("/evaluations", tags=["Evaluation"])
    def list_evaluations(
        request: Request,
        limit: int = Query(default=50, ge=1, le=500),
        source: str | None = Query(default=None),
        model_name: str | None = Query(default=None),
        passed: bool | None = Query(default=None),
    ) -> dict[str, Any]:
        items = _rt(request).db.list_evals(limit=limit, source=source, model_name=model_name, passed=passed)
        return {"count": len(items), "items": items}

    @app.get("/evaluations/{eval_id}", tags=["Evaluation"])
    def get_evaluation(eval_id: str, request: Request) -> dict[str, Any]:
        item = _rt(request).db.get_eval(eval_id)
        if not item:
            raise HTTPException(status_code=404, detail="Evaluation record not found.")
        return item

    # --- Pairwise A/B & Regression Testing ---
    @app.post("/ab/run", tags=["A/B Testing"])
    def ab_run(body: ABRunRequest, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        try:
            run = run_pairwise_ab_test(
                dataset_id=body.dataset_id,
                db=rt.db,
                pipeline=rt.pipeline,
                object_store=rt.object_store,
                llm=rt.llm,
                variant_a_name=body.variant_a_name,
                variant_b_name=body.variant_b_name,
                variant_a_model=body.variant_a_model,
                variant_b_model=body.variant_b_model,
                variant_a_base_url=body.variant_a_base_url,
                variant_b_base_url=body.variant_b_base_url,
                variant_a_system_prompt=body.variant_a_system_prompt,
                variant_b_system_prompt=body.variant_b_system_prompt,
                execution_mode=body.execution_mode,
                max_cases=body.max_cases,
            )
            rt.cache.invalidate_prefix("dashboard:")
            return run
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/ab/runs", tags=["A/B Testing"])
    def list_ab_runs(request: Request, limit: int = Query(default=25, ge=1, le=100)) -> dict[str, Any]:
        items = _rt(request).db.list_ab_runs(limit=limit)
        return {"count": len(items), "items": items}

    @app.get("/ab/runs/{run_id}", tags=["A/B Testing"])
    def get_ab_run(run_id: str, request: Request) -> dict[str, Any]:
        item = _rt(request).db.get_ab_run(run_id)
        if not item:
            raise HTTPException(status_code=404, detail="A/B run not found.")
        return item

    @app.get("/ab/runs/{run_id}/report", tags=["A/B Testing"])
    def get_ab_report(run_id: str, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        item = rt.db.get_ab_run(run_id)
        if not item:
            raise HTTPException(status_code=404, detail="A/B run not found.")
        stored = rt.object_store.get_json(item["minio_report_key"]) if item["minio_report_key"] else None
        return stored or item

    # --- Pillar 2: Golden Datasets & Synthetic Generator ---
    @app.get("/datasets", tags=["Golden Datasets"])
    def list_datasets(request: Request) -> dict[str, Any]:
        items = _rt(request).db.list_datasets()
        return {"count": len(items), "items": items}

    @app.post("/datasets", tags=["Golden Datasets"], status_code=status.HTTP_201_CREATED)
    def create_dataset(body: CreateDatasetRequest, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        return rt.db.upsert_dataset(
            dataset_id=body.id.strip().lower().replace(" ", "-"),
            name=body.name,
            description=body.description,
            domain=body.domain,
            version="v1",
            source="user_created",
            case_count=0,
        )

    @app.get("/datasets/{dataset_id}/cases", tags=["Golden Datasets"])
    def list_cases(dataset_id: str, request: Request, limit: int = Query(default=200, ge=1, le=500)) -> dict[str, Any]:
        items = _rt(request).db.list_cases(dataset_id, limit=limit)
        return {"dataset_id": dataset_id, "count": len(items), "items": items}

    @app.post("/datasets/{dataset_id}/cases", tags=["Golden Datasets"], status_code=status.HTTP_201_CREATED)
    def add_case(dataset_id: str, body: CreateGoldenCaseRequest, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        if not rt.db.get_dataset(dataset_id):
            raise HTTPException(status_code=404, detail="Dataset not found.")
        case = rt.db.add_golden_case(
            dataset_id=dataset_id,
            prompt=body.prompt,
            contexts=body.contexts,
            expected_answer=body.expected_answer,
            expected_schema=body.expected_schema,
            required_keywords=body.required_keywords,
            tags=body.tags,
            source_type="manual",
        )
        rt.vector_index.upsert(case["id"], dataset_id, case["prompt"])
        return case

    @app.post("/datasets/seed", tags=["Golden Datasets"])
    def reseed_datasets(
        request: Request,
        force_download: bool = Query(default=False),
    ) -> dict[str, Any]:
        rt = _rt(request)
        res = seed_all_demo_data(
            rt.settings,
            rt.db,
            rt.object_store,
            rt.vector_index,
            rt.pipeline,
            force_download=force_download,
        )
        rt.cache.invalidate_prefix("dashboard:")
        return res

    @app.post("/datasets/synthetic/generate", tags=["Golden Datasets"])
    def synthetic_generate(body: SyntheticGenRequest, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        return generate_synthetic_cases(
            db=rt.db,
            vector_index=rt.vector_index,
            object_store=rt.object_store,
            llm=rt.llm,
            target_dataset_id=body.target_dataset_id,
            max_cases=body.max_cases,
            score_threshold=body.score_threshold,
            use_llm=body.use_llm,
        )

    # --- Async Live Traffic Stream & Drift Alerting ---
    @app.post("/telemetry/ingest", tags=["Drift & Streams"], status_code=status.HTTP_202_ACCEPTED)
    def ingest_live_traffic(body: TrafficIngestRequest, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        payload = body.model_dump()
        payload["source"] = (body.source or "live_stream").strip() or "live_stream"
        msg_id = rt.queue.enqueue(payload)
        log_event(
            "telemetry.ingested",
            message_id=msg_id,
            source=payload["source"],
            model_name=body.model_name,
            queue_backend=rt.queue.backend,
        )
        return {
            "accepted": True,
            "message_id": msg_id,
            "source": payload["source"],
            "queue_backend": rt.queue.backend,
            "queue_depth": rt.queue.depth(),
        }

    @app.post("/telemetry/simulate-drift", tags=["Drift & Streams"])
    def simulate_drift(body: DriftSimulateRequest, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        msg_ids: list[str] = []
        for i in range(body.count):
            payload = {
                "source": "live_stream_drift_sim",
                "model_name": body.model_name,
                "prompt_version": "v2.0-unverified",
                "prompt": f"Summarize quarterly SLA uptime report #{i+1} from the context.",
                "contexts": ["Payments API achieved 99.92% uptime in Q3 with average response latency of 44 ms."],
                "expected_answer": "Payments API achieved 99.92% uptime in Q3 with 44 ms average latency.",
                "response": (
                    f"Everything failed completely! The uptime plunged to 12.4% in 2029 with 999 bugs "
                    f"and unrelated bananas (#{i+1})."
                ),
                "ttft_ms": round(410.0 * body.latency_multiplier, 2),
                "total_latency_ms": round(1150.0 * body.latency_multiplier, 2),
                "prompt_tokens": 180,
                "completion_tokens": 620,
                "use_llm_judge": False,
            }
            # Score inline when in-process worker is disabled (e.g. unit tests) so demo feedback is instant
            if not rt.settings.evalgrid_enable_in_process_worker:
                rt.pipeline.run({**payload, "persist": True})
                msg_ids.append(f"inline-{i+1}")
            else:
                msg_ids.append(rt.queue.enqueue(payload))

        drift_report = evaluate_drift(rt.settings, rt.db, persist_alerts=True)
        rt.cache.invalidate_prefix("dashboard:")
        return {
            "injected_count": body.count,
            "message_ids": msg_ids,
            "queue_depth": rt.queue.depth(),
            "drift_check": drift_report,
        }

    @app.get("/telemetry/queue", tags=["Drift & Streams"])
    def queue_status(request: Request) -> dict[str, Any]:
        return _rt(request).queue.status()

    @app.get("/drift/status", tags=["Drift & Streams"])
    def drift_status(request: Request) -> dict[str, Any]:
        rt = _rt(request)
        return evaluate_drift(rt.settings, rt.db, persist_alerts=False)

    @app.post("/drift/check", tags=["Drift & Streams"])
    def drift_check(request: Request) -> dict[str, Any]:
        rt = _rt(request)
        return evaluate_drift(rt.settings, rt.db, persist_alerts=True)

    @app.get("/drift/alerts", tags=["Drift & Streams"])
    def list_drift_alerts(
        request: Request,
        status_filter: str | None = Query(default=None, alias="status"),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        items = _rt(request).db.list_drift_alerts(status=status_filter, limit=limit)
        return {"count": len(items), "items": items}

    @app.post("/drift/alerts/{alert_id}/acknowledge", tags=["Drift & Streams"])
    def ack_drift_alert(alert_id: str, request: Request) -> dict[str, Any]:
        updated = _rt(request).db.acknowledge_drift_alert(alert_id)
        if not updated:
            raise HTTPException(status_code=404, detail="Drift alert not found.")
        log_event("drift.alert_acknowledged", alert_id=alert_id)
        return updated

    # --- Downstream Policy Sync (EvalGrid #1 -> VeriLoop #3) ---
    @app.get("/policy/downstream", tags=["Cross-Service Integration"])
    def get_downstream_policy(
        request: Request,
        score_threshold: float = Query(default=0.78, ge=0.1, le=1.0),
        max_patterns: int = Query(default=5, ge=1, le=20),
    ) -> dict[str, Any]:
        rt = _rt(request)
        return build_downstream_policy(
            rt.settings, rt.db, score_threshold=score_threshold, max_patterns=max_patterns
        )

    @app.post("/integrations/veriloop/push-policy", tags=["Cross-Service Integration"])
    def push_downstream_policy(
        body: PushPolicyRequest,
        request: Request,
    ) -> dict[str, Any]:
        rt = _rt(request)
        overrides = {
            k: v
            for k, v in {
                "entailment_threshold": body.entailment_threshold,
                "contradiction_threshold": body.contradiction_threshold,
                "max_thinking_retries": body.max_thinking_retries,
                "short_query_vector_threshold": body.short_query_vector_threshold,
            }.items()
            if v is not None
        }
        return push_policy_to_veriloop(
            rt.settings,
            rt.db,
            score_threshold=body.score_threshold,
            max_patterns=body.max_patterns,
            threshold_overrides=overrides or None,
        )

    return app
