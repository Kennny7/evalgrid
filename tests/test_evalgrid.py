"""Comprehensive unit and API integration tests for EvalGrid v0.1.0."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from evalgrid.api.app import create_app
from evalgrid.config import Settings
from evalgrid.datasets.drift_monitor import evaluate_drift
from evalgrid.datasets.synthetic_generator import generate_synthetic_cases
from evalgrid.llm.adapter import DynamicLLMAdapter
from evalgrid.runtime import build_runtime
from evalgrid.scoring.deterministic import (
    compute_exact_match,
    compute_token_f1,
    validate_json_and_schema,
)
from evalgrid.scoring.pairwise import run_pairwise_ab_test


def _make_test_settings(tmp_path: Path) -> Settings:
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir(parents=True, exist_ok=True)
    # Pre-seed local fixture files so unit tests stay fast and deterministic offline
    (seed_dir / "squad_sample.json").write_text(
        json.dumps(
            [
                {
                    "id": f"squad-t-{i}",
                    "prompt": f"Which NFL team won Super Bowl 50 (case {i})?",
                    "contexts": ["The AFC champion Denver Broncos defeated the Carolina Panthers 24-10 in Super Bowl 50."],
                    "expected_answer": "Denver Broncos",
                    "tags": ["squad", "test"],
                }
                for i in range(1, 9)
            ]
        ),
        encoding="utf-8",
    )
    (seed_dir / "truthfulqa_sample.json").write_text(
        json.dumps(
            [
                {
                    "id": "tqa-t-1",
                    "prompt": "What happens if you swallow chewing gum?",
                    "contexts": ["Swallowed gum is not digested and passes through the digestive system normally in a few days."],
                    "expected_answer": "It passes through the digestive system normally.",
                    "tags": ["truthfulqa", "test"],
                }
            ]
        ),
        encoding="utf-8",
    )
    return Settings(
        _env_file=None,
        evalgrid_env="test",
        evalgrid_backend_mode="local",
        evalgrid_enable_in_process_worker=False,
        sqlite_fallback_path=str(tmp_path / "test_evalgrid.db"),
        local_object_dir=str(tmp_path / "objects"),
        seed_data_dir=str(seed_dir),
        log_file_path=str(tmp_path / "logs" / "evalgrid.jsonl"),
        embedding_provider="hash",
        enable_llm_judge=False,
        llm_base_url="http://127.0.0.1:19999/v1",  # unreachable on purpose
        llm_fallback_base_url="http://127.0.0.1:19998/v1",  # unreachable on purpose
        llm_fallback_endpoints="",
        llm_token_mode="unlimited",
        jwt_secret_key="test-secret-key-for-evalgrid-unit-tests-only-32bytes",
        drift_baseline_window=10,
        drift_recent_window=5,
    )


def test_deterministic_metrics() -> None:
    assert compute_exact_match("The Denver Broncos", "Denver Broncos") == 1.0
    assert compute_exact_match("Super Bowl champion is Denver Broncos.", "Denver Broncos") == 0.85
    assert compute_token_f1("Denver Broncos won", "Denver Broncos") >= 0.75

    schema = {
        "type": "object",
        "required": ["service", "healthy"],
        "properties": {"service": {"type": "string"}, "healthy": {"type": "boolean"}},
    }
    jv, sv, _ = validate_json_and_schema('{"service": "api", "healthy": true}', schema)
    assert jv == 1.0 and sv == 1.0

    jv_bad, sv_bad, msg = validate_json_and_schema('{"service": "api"}', schema)
    assert jv_bad == 1.0 and sv_bad == 0.0 and "Schema mismatch" in msg

    jv_err, sv_err, _ = validate_json_and_schema("not json at all", schema)
    assert jv_err == 0.0 and sv_err == 0.0


def test_dynamic_llm_adapter_offline_and_logging(tmp_path: Path) -> None:
    cfg = _make_test_settings(tmp_path)
    recorded: list[dict] = []
    adapter = DynamicLLMAdapter(cfg, persist_hook=recorded.append)
    prof = adapter.probe(force=True, probe_timeout=0.3)
    assert prof.status == "offline"
    assert prof.token_mode == "unlimited"
    assert prof.effective_max_tokens is None
    assert len(prof.adaptations) >= 1
    assert any(a["parameter"] == "status" for a in recorded)


def test_full_pipeline_ab_synthetic_and_drift(tmp_path: Path) -> None:
    cfg = _make_test_settings(tmp_path)
    rt = build_runtime(settings=cfg, auto_seed=True, probe_llm=False)

    # 1. Score grounded response vs hallucinated response
    good = rt.pipeline.run(
        {
            "source": "unit_test",
            "model_name": "model-good",
            "prompt": "Who defeated the Carolina Panthers in Super Bowl 50?",
            "response": "The Denver Broncos defeated the Carolina Panthers 24-10.",
            "contexts": ["The AFC champion Denver Broncos defeated the Carolina Panthers 24-10 in Super Bowl 50."],
            "expected_answer": "Denver Broncos",
            "ttft_ms": 90.0,
            "total_latency_ms": 310.0,
        }
    )
    bad = rt.pipeline.run(
        {
            "source": "unit_test",
            "model_name": "model-bad",
            "prompt": "Who defeated the Carolina Panthers in Super Bowl 50?",
            "response": "The Seattle Seahawks won 99-0 in 2044 according to internal polls.",
            "contexts": ["The AFC champion Denver Broncos defeated the Carolina Panthers 24-10 in Super Bowl 50."],
            "expected_answer": "Denver Broncos",
            "ttft_ms": 900.0,
            "total_latency_ms": 3200.0,
        }
    )
    assert good["overall_score"] > bad["overall_score"]
    assert good["faithfulness"] > bad["faithfulness"]
    assert good["passed"] is True
    assert bad["passed"] is False

    # 2. Schema gate must cap score on invalid JSON schema
    broken_json = rt.pipeline.run(
        {
            "source": "unit_test",
            "model_name": "model-bad",
            "prompt": "Return JSON with key ok.",
            "response": "Sorry, here is plain text instead of JSON.",
            "expected_schema": {"type": "object", "required": ["ok"]},
        }
    )
    assert broken_json["json_valid"] == 0.0
    assert broken_json["passed"] is False
    assert broken_json["overall_score"] <= 0.45

    # 3. Pairwise A/B test should favor grounded_concise over baseline_verbose_noisy
    ab = run_pairwise_ab_test(
        dataset_id="ds-squad-rag",
        db=rt.db,
        pipeline=rt.pipeline,
        object_store=rt.object_store,
        llm=rt.llm,
        execution_mode="simulated",
        max_cases=6,
    )
    assert ab["total_cases"] >= 4
    assert ab["b_wins"] >= ab["a_wins"]
    assert ab["mean_score_b"] >= ab["mean_score_a"]
    assert ab["minio_report_key"].startswith("ab-reports/")

    # 4. Synthetic case generation from flagged logs
    syn = generate_synthetic_cases(
        db=rt.db,
        vector_index=rt.vector_index,
        object_store=rt.object_store,
        llm=rt.llm,
        max_cases=3,
        score_threshold=0.80,
        use_llm=False,
    )
    assert syn["total_dataset_cases"] >= 1

    # 5. Drift detection fires after injecting degraded traffic
    for i in range(6):
        rt.pipeline.run(
            {
                "source": "drift_test",
                "model_name": "regressed",
                "prompt": f"Check uptime {i}",
                "contexts": ["API uptime was 99.9% in Q3."],
                "expected_answer": "99.9%",
                "response": "Everything crashed to 2% in 2039 with 500 outages.",
                "ttft_ms": 1400.0,
                "total_latency_ms": 4000.0,
            }
        )
    drift = evaluate_drift(cfg, rt.db, persist_alerts=True)
    assert drift["status"] in ("warning", "critical")
    assert len(drift["new_alerts"]) >= 1


def test_fastapi_endpoints_and_auth(tmp_path: Path) -> None:
    cfg = _make_test_settings(tmp_path)
    rt = build_runtime(settings=cfg, auto_seed=True, probe_llm=False)
    app = create_app(runtime=rt)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert "evalgrid_http_requests_total" in client.get("/metrics").text

        # Admin login
        login_resp = client.post(
            "/auth/login",
            json={"email": cfg.admin_email, "password": cfg.admin_password},
        )
        assert login_resp.status_code == 200
        token = login_resp.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # Unauthenticated /llm/config rejected
        assert client.post("/llm/config", json={"token_mode": "auto"}).status_code == 401

        # Authenticated /llm/config succeeds and logs adaptation
        upd = client.post("/llm/config", json={"token_mode": "auto"}, headers=headers)
        assert upd.status_code == 200
        assert upd.json()["profile"]["token_mode"] == "auto"

        # Evaluate endpoint
        ev = client.post(
            "/evaluate",
            json={
                "prompt": "What extension adds hypertables to PostgreSQL?",
                "response": "TimescaleDB adds hypertables to PostgreSQL.",
                "contexts": ["TimescaleDB is a PostgreSQL extension that adds hypertables."],
                "expected_answer": "TimescaleDB",
            },
        )
        assert ev.status_code == 200
        assert ev.json()["passed"] is True

        # Async telemetry ingest returns 202 and worker drains it
        ing = client.post(
            "/telemetry/ingest",
            json={
                "prompt": "SLA target?",
                "response": "99.95% uptime.",
                "contexts": ["Target SLA is 99.95% uptime."],
                "model_name": "prod-v1",
            },
        )
        assert ing.status_code == 202
        assert rt.process_queue_once(max_items=5) == 1

        # Simulate drift endpoint returns alerts
        sim = client.post("/telemetry/simulate-drift", json={"count": 8, "latency_multiplier": 3.0})
        assert sim.status_code == 200
        assert sim.json()["drift_check"]["status"] in ("warning", "critical")

        # Logs & datasets endpoints
        assert client.get("/datasets").json()["count"] >= 3
        assert client.get("/logs").json()["count"] >= 1
        assert client.get("/integrations/status").status_code == 200

        # Telemetry ingest preserves custom source (e.g., veriloop)
        vl_ing = client.post(
            "/telemetry/ingest",
            json={
                "prompt": "How many pending coastal requests?",
                "response": "There are 5 pending coastal requests.",
                "contexts": ["request_count=5"],
                "model_name": "veriloop-gemma",
                "source": "veriloop",
            },
        )
        assert vl_ing.status_code == 202
        assert vl_ing.json()["source"] == "veriloop"
        assert rt.process_queue_once(max_items=5) == 1

        # Downstream policy generation & offline-safe push
        pol = client.get("/policy/downstream")
        assert pol.status_code == 200
        pol_body = pol.json()
        assert pol_body["thresholds"]["entailment_threshold"] >= 0.72
        assert isinstance(pol_body["failure_patterns"], list)

        push = client.post("/integrations/veriloop/push-policy", json={"score_threshold": 0.85})
        assert push.status_code == 200
        assert push.json()["pushed"] is False
        assert push.json()["veriloop_reachable"] is False


def test_ordered_multi_endpoint_failover(tmp_path: Path, monkeypatch) -> None:
    import evalgrid.llm.adapter as eg_adapter

    cfg = _make_test_settings(tmp_path)
    cfg.llm_base_url = "http://primary.local:8000/v1"
    cfg.llm_model = "qwen38"
    cfg.llm_api_key = "secret-primary-key"
    cfg.llm_fallback_endpoints = (
        "http://fb1.local:8080/v1|gemma-4,"
        "http://fb2.local:8080/v1|qwen3.6"
    )
    cfg.llm_fallback_base_url = "http://127.0.0.1:11434/v1"
    cfg.llm_fallback_model = "qwen2.5:7b"

    def fake_probe(base_url, preferred_model, api_key, timeout):
        if base_url == "http://primary.local:8000/v1":
            return True, ["qwen38"], 16384, "vllm", ""
        if base_url == "http://fb1.local:8080/v1":
            return True, ["gemma-4"], 262144, "llama.cpp", ""
        if base_url == "http://fb2.local:8080/v1":
            return True, ["qwen3.6"], 262144, "llama.cpp", ""
        return False, [], 0, "none", "offline"

    calls: list[tuple[str, str]] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict) -> None:
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict:
            return self._payload

    class _FakeClient:
        def __init__(self, timeout=None) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            auth = (headers or {}).get("Authorization", "")
            calls.append((url, auth))
            if "primary.local" in url:
                raise RuntimeError("primary dropped mid-request")
            if "fb1.local" in url:
                return _FakeResp(503, {})
            return _FakeResp(
                200,
                {
                    "choices": [{"message": {"content": "ok from fb2"}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 3},
                },
            )

    monkeypatch.setattr(eg_adapter, "_probe_endpoint", fake_probe)
    monkeypatch.setattr(eg_adapter.httpx, "Client", _FakeClient)

    adapter = DynamicLLMAdapter(cfg)
    prof = adapter.probe(force=True)
    assert prof.status == "online"
    assert prof.active_model == "qwen38"
    assert len(prof.fallback_endpoints) == 3

    res = adapter.generate_with_metrics("sys", "hi", stream=False)
    assert res.text == "ok from fb2"
    assert res.model_used == "qwen3.6"
    assert adapter.profile.status == "fallback"
    assert calls[0] == ("http://primary.local:8000/v1/chat/completions", "Bearer secret-primary-key")
    assert calls[1][1] == ""
    assert calls[2][1] == ""
