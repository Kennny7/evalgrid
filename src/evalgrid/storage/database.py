"""TimescaleDB / PostgreSQL 16 repository with SQLite local mode and YugabyteDB archive mirror."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    Table,
    Text,
    create_engine,
    desc,
    func,
    select,
    text,
)
from sqlalchemy.engine import Engine

from evalgrid.config import Settings
from evalgrid.logging_setup import log_event


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _jdump(val: Any) -> str:
    return json.dumps(val, default=str, ensure_ascii=False)


def _jload(val: Any, default: Any) -> Any:
    if val is None:
        return default
    if isinstance(val, (dict, list)):
        return val
    try:
        return json.loads(str(val))
    except Exception:
        return default


class DatabaseRepository:
    """Unified time-series persistence layer for EvalGrid (TimescaleDB or SQLite)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.backend = "sqlite"
        self.timescale_hypertable = False
        self.yugabyte_connected = False
        self._lock = threading.Lock()
        self.meta = MetaData()
        self._define_tables()
        self.engine: Engine = self._init_primary_engine()
        self.yb_engine: Engine | None = self._init_yugabyte_mirror()
        self._bootstrap_schema()

    def _define_tables(self) -> None:
        self.users = Table(
            "users",
            self.meta,
            Column("id", Text, primary_key=True),
            Column("email", Text, unique=True, nullable=False),
            Column("full_name", Text, nullable=False),
            Column("password_hash", Text, nullable=False),
            Column("role", Text, nullable=False, default="viewer"),
            Column("created_at", DateTime(timezone=True), nullable=False, default=_utcnow),
        )
        self.golden_datasets = Table(
            "golden_datasets",
            self.meta,
            Column("id", Text, primary_key=True),
            Column("name", Text, nullable=False),
            Column("description", Text, nullable=False, default=""),
            Column("domain", Text, nullable=False, default="general"),
            Column("version", Text, nullable=False, default="v1"),
            Column("source", Text, nullable=False, default="curated"),
            Column("minio_key", Text, nullable=False, default=""),
            Column("case_count", Integer, nullable=False, default=0),
            Column("created_at", DateTime(timezone=True), nullable=False, default=_utcnow),
            Column("updated_at", DateTime(timezone=True), nullable=False, default=_utcnow),
        )
        self.golden_cases = Table(
            "golden_cases",
            self.meta,
            Column("id", Text, primary_key=True),
            Column("dataset_id", Text, nullable=False, index=True),
            Column("prompt", Text, nullable=False),
            Column("contexts_json", Text, nullable=False, default="[]"),
            Column("expected_answer", Text, nullable=False, default=""),
            Column("expected_schema_json", Text, nullable=True),
            Column("required_keywords_json", Text, nullable=False, default="[]"),
            Column("tags_json", Text, nullable=False, default="[]"),
            Column("source_type", Text, nullable=False, default="public_dataset"),
            Column("created_at", DateTime(timezone=True), nullable=False, default=_utcnow),
        )
        self.eval_results = Table(
            "eval_results",
            self.meta,
            Column("id", Text, primary_key=True),
            Column("created_at", DateTime(timezone=True), nullable=False, index=True, default=_utcnow),
            Column("source", Text, nullable=False, default="api"),
            Column("model_name", Text, nullable=False, default="unknown"),
            Column("prompt_version", Text, nullable=False, default="v1"),
            Column("dataset_id", Text, nullable=True),
            Column("case_id", Text, nullable=True),
            Column("prompt", Text, nullable=False),
            Column("response", Text, nullable=False),
            Column("contexts_json", Text, nullable=False, default="[]"),
            Column("expected_answer", Text, nullable=False, default=""),
            Column("exact_match", Float, nullable=False, default=0.0),
            Column("token_f1", Float, nullable=False, default=0.0),
            Column("json_valid", Float, nullable=True),
            Column("schema_valid", Float, nullable=True),
            Column("ttft_ms", Float, nullable=False, default=0.0),
            Column("total_latency_ms", Float, nullable=False, default=0.0),
            Column("prompt_tokens", Integer, nullable=False, default=0),
            Column("completion_tokens", Integer, nullable=False, default=0),
            Column("estimated_cost_usd", Float, nullable=False, default=0.0),
            Column("faithfulness", Float, nullable=False, default=0.0),
            Column("answer_relevance", Float, nullable=False, default=0.0),
            Column("context_precision", Float, nullable=False, default=0.0),
            Column("context_recall", Float, nullable=False, default=0.0),
            Column("overall_score", Float, nullable=False, default=0.0),
            Column("passed", Boolean, nullable=False, default=False),
            Column("judge_mode", Text, nullable=False, default="hybrid_embedding_nli"),
            Column("details_json", Text, nullable=False, default="{}"),
        )
        self.ab_runs = Table(
            "ab_runs",
            self.meta,
            Column("id", Text, primary_key=True),
            Column("dataset_id", Text, nullable=False),
            Column("variant_a_name", Text, nullable=False),
            Column("variant_b_name", Text, nullable=False),
            Column("variant_a_model", Text, nullable=False),
            Column("variant_b_model", Text, nullable=False),
            Column("total_cases", Integer, nullable=False, default=0),
            Column("a_wins", Integer, nullable=False, default=0),
            Column("b_wins", Integer, nullable=False, default=0),
            Column("ties", Integer, nullable=False, default=0),
            Column("b_win_rate", Float, nullable=False, default=0.0),
            Column("mean_score_a", Float, nullable=False, default=0.0),
            Column("mean_score_b", Float, nullable=False, default=0.0),
            Column("mean_delta", Float, nullable=False, default=0.0),
            Column("ci_low", Float, nullable=False, default=0.0),
            Column("ci_high", Float, nullable=False, default=0.0),
            Column("p_value", Float, nullable=False, default=1.0),
            Column("statistically_significant", Boolean, nullable=False, default=False),
            Column("recommendation", Text, nullable=False, default="INCONCLUSIVE"),
            Column("minio_report_key", Text, nullable=False, default=""),
            Column("summary_json", Text, nullable=False, default="{}"),
            Column("created_at", DateTime(timezone=True), nullable=False, default=_utcnow),
        )
        self.drift_alerts = Table(
            "drift_alerts",
            self.meta,
            Column("id", Text, primary_key=True),
            Column("metric", Text, nullable=False),
            Column("severity", Text, nullable=False),
            Column("baseline_value", Float, nullable=False),
            Column("recent_value", Float, nullable=False),
            Column("delta", Float, nullable=False),
            Column("pct_change", Float, nullable=False),
            Column("z_score", Float, nullable=False, default=0.0),
            Column("message", Text, nullable=False),
            Column("status", Text, nullable=False, default="open"),
            Column("created_at", DateTime(timezone=True), nullable=False, default=_utcnow),
            Column("acknowledged_at", DateTime(timezone=True), nullable=True),
        )
        self.llm_adaptations = Table(
            "llm_adaptations",
            self.meta,
            Column("id", Text, primary_key=True),
            Column("parameter", Text, nullable=False),
            Column("previous_value", Text, nullable=False),
            Column("new_value", Text, nullable=False),
            Column("reason", Text, nullable=False),
            Column("active_base_url", Text, nullable=False, default=""),
            Column("active_model", Text, nullable=False, default=""),
            Column("created_at", DateTime(timezone=True), nullable=False, default=_utcnow),
        )

    def _init_primary_engine(self) -> Engine:
        if self.settings.is_production:
            try:
                eng = create_engine(self.settings.database_url, pool_pre_ping=True, future=True)
                with eng.connect() as conn:
                    conn.execute(text("SELECT 1"))
                self.backend = "timescaledb"
                log_event("storage.database_connected", backend="timescaledb")
                return eng
            except Exception as exc:
                log_event("storage.database_fallback_sqlite", level="WARNING", error=str(exc))

        sqlite_url = f"sqlite:///{self.settings.sqlite_fallback_path}"
        eng = create_engine(
            sqlite_url,
            connect_args={"check_same_thread": False},
            future=True,
        )
        self.backend = "sqlite"
        return eng

    def _init_yugabyte_mirror(self) -> Engine | None:
        if not (self.settings.is_production and self.settings.yugabyte_mirror_enabled):
            return None
        try:
            eng = create_engine(self.settings.yugabyte_database_url, pool_pre_ping=True, future=True)
            with eng.connect() as conn:
                conn.execute(text("SELECT 1"))
            self.yugabyte_connected = True
            log_event("storage.yugabyte_mirror_connected")
            return eng
        except Exception as exc:
            log_event("storage.yugabyte_mirror_unavailable", level="WARNING", error=str(exc))
            return None

    def _bootstrap_schema(self) -> None:
        if self.backend == "timescaledb":
            # Production schema may already be initialized by init-timescaledb.sql
            try:
                with self.engine.begin() as conn:
                    res = conn.execute(
                        text("SELECT extname FROM pg_extension WHERE extname = 'timescaledb'")
                    ).fetchone()
                    self.timescale_hypertable = bool(res)
            except Exception:
                pass
            # Verify tables exist (do not override hypertable composite PK)
            try:
                with self.engine.connect() as conn:
                    conn.execute(text("SELECT 1 FROM eval_results LIMIT 1"))
                return
            except Exception:
                pass
        self.meta.create_all(self.engine)

    # --- Users ---
    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.users).where(self.users.c.email == email.lower().strip())
            ).mappings().first()
            return dict(row) if row else None

    def create_user(
        self, email: str, full_name: str, password_hash: str, role: str = "viewer"
    ) -> dict[str, Any]:
        uid = f"usr-{uuid.uuid4().hex[:10]}"
        now = _utcnow()
        row = {
            "id": uid,
            "email": email.lower().strip(),
            "full_name": full_name.strip(),
            "password_hash": password_hash,
            "role": role,
            "created_at": now,
        }
        with self.engine.begin() as conn:
            conn.execute(self.users.insert().values(**row))
        return {k: v for k, v in row.items() if k != "password_hash"}

    # --- Golden Datasets ---
    def upsert_dataset(
        self,
        dataset_id: str,
        name: str,
        description: str,
        domain: str = "general",
        version: str = "v1",
        source: str = "curated",
        minio_key: str = "",
        case_count: int = 0,
    ) -> dict[str, Any]:
        now = _utcnow()
        with self.engine.begin() as conn:
            existing = conn.execute(
                select(self.golden_datasets).where(self.golden_datasets.c.id == dataset_id)
            ).mappings().first()
            if existing:
                conn.execute(
                    self.golden_datasets.update()
                    .where(self.golden_datasets.c.id == dataset_id)
                    .values(
                        name=name,
                        description=description,
                        domain=domain,
                        version=version,
                        source=source,
                        minio_key=minio_key or existing["minio_key"],
                        case_count=case_count,
                        updated_at=now,
                    )
                )
            else:
                conn.execute(
                    self.golden_datasets.insert().values(
                        id=dataset_id,
                        name=name,
                        description=description,
                        domain=domain,
                        version=version,
                        source=source,
                        minio_key=minio_key,
                        case_count=case_count,
                        created_at=now,
                        updated_at=now,
                    )
                )
        return self.get_dataset(dataset_id) or {}

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.golden_datasets).where(self.golden_datasets.c.id == dataset_id)
            ).mappings().first()
            if not row:
                return None
            out = dict(row)
            out["created_at"] = str(out["created_at"])
            out["updated_at"] = str(out["updated_at"])
            return out

    def list_datasets(self) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(self.golden_datasets).order_by(desc(self.golden_datasets.c.updated_at))
            ).mappings().all()
            out = []
            for r in rows:
                d = dict(r)
                d["created_at"] = str(d["created_at"])
                d["updated_at"] = str(d["updated_at"])
                out.append(d)
            return out

    def add_golden_case(
        self,
        dataset_id: str,
        prompt: str,
        contexts: list[str],
        expected_answer: str,
        expected_schema: dict[str, Any] | None = None,
        required_keywords: list[str] | None = None,
        tags: list[str] | None = None,
        source_type: str = "public_dataset",
        case_id: str | None = None,
    ) -> dict[str, Any]:
        cid = case_id or f"case-{uuid.uuid4().hex[:10]}"
        now = _utcnow()
        row = {
            "id": cid,
            "dataset_id": dataset_id,
            "prompt": prompt,
            "contexts_json": _jdump(contexts),
            "expected_answer": expected_answer,
            "expected_schema_json": _jdump(expected_schema) if expected_schema is not None else None,
            "required_keywords_json": _jdump(required_keywords or []),
            "tags_json": _jdump(tags or []),
            "source_type": source_type,
            "created_at": now,
        }
        with self.engine.begin() as conn:
            exists = conn.execute(
                select(self.golden_cases.c.id).where(self.golden_cases.c.id == cid)
            ).first()
            if not exists:
                conn.execute(self.golden_cases.insert().values(**row))
            cnt = conn.execute(
                select(func.count()).select_from(self.golden_cases).where(self.golden_cases.c.dataset_id == dataset_id)
            ).scalar_one()
            conn.execute(
                self.golden_datasets.update()
                .where(self.golden_datasets.c.id == dataset_id)
                .values(case_count=int(cnt), updated_at=now)
            )
        return self._format_case(row)

    def list_cases(self, dataset_id: str, limit: int = 200) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(self.golden_cases)
                .where(self.golden_cases.c.dataset_id == dataset_id)
                .order_by(self.golden_cases.c.created_at)
                .limit(limit)
            ).mappings().all()
            return [self._format_case(dict(r)) for r in rows]

    @staticmethod
    def _format_case(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["id"],
            "dataset_id": row["dataset_id"],
            "prompt": row["prompt"],
            "contexts": _jload(row.get("contexts_json"), []),
            "expected_answer": row.get("expected_answer", ""),
            "expected_schema": _jload(row.get("expected_schema_json"), None)
            if row.get("expected_schema_json")
            else None,
            "required_keywords": _jload(row.get("required_keywords_json"), []),
            "tags": _jload(row.get("tags_json"), []),
            "source_type": row.get("source_type", "public_dataset"),
            "created_at": str(row.get("created_at", "")),
        }

    # --- Evaluations ---
    def save_eval_result(self, result: dict[str, Any]) -> dict[str, Any]:
        eid = result.get("id") or f"ev-{uuid.uuid4().hex[:12]}"
        created_at = result.get("created_at") or _utcnow()
        if isinstance(created_at, str):
            try:
                created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            except ValueError:
                created_at = _utcnow()

        row = {
            "id": eid,
            "created_at": created_at,
            "source": str(result.get("source", "api")),
            "model_name": str(result.get("model_name", "unknown")),
            "prompt_version": str(result.get("prompt_version", "v1")),
            "dataset_id": result.get("dataset_id"),
            "case_id": result.get("case_id"),
            "prompt": str(result.get("prompt", "")),
            "response": str(result.get("response", "")),
            "contexts_json": _jdump(result.get("contexts", [])),
            "expected_answer": str(result.get("expected_answer", "")),
            "exact_match": float(result.get("exact_match", 0.0)),
            "token_f1": float(result.get("token_f1", 0.0)),
            "json_valid": float(result["json_valid"]) if result.get("json_valid") is not None else None,
            "schema_valid": float(result["schema_valid"]) if result.get("schema_valid") is not None else None,
            "ttft_ms": float(result.get("ttft_ms", 0.0)),
            "total_latency_ms": float(result.get("total_latency_ms", 0.0)),
            "prompt_tokens": int(result.get("prompt_tokens", 0)),
            "completion_tokens": int(result.get("completion_tokens", 0)),
            "estimated_cost_usd": float(result.get("estimated_cost_usd", 0.0)),
            "faithfulness": float(result.get("faithfulness", 0.0)),
            "answer_relevance": float(result.get("answer_relevance", 0.0)),
            "context_precision": float(result.get("context_precision", 0.0)),
            "context_recall": float(result.get("context_recall", 0.0)),
            "overall_score": float(result.get("overall_score", 0.0)),
            "passed": bool(result.get("passed", False)),
            "judge_mode": str(result.get("judge_mode", "hybrid_embedding_nli")),
            "details_json": _jdump(result.get("details", {})),
        }
        with self._lock, self.engine.begin() as conn:
            conn.execute(self.eval_results.insert().values(**row))

        self._mirror_eval_to_yugabyte(row)
        return self._format_eval(row)

    def _mirror_eval_to_yugabyte(self, row: dict[str, Any]) -> None:
        if self.yb_engine is None:
            return
        try:
            with self.yb_engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO eval_audit_archive (
                            eval_id, model_name, prompt_version, source,
                            overall_score, faithfulness, answer_relevance,
                            total_latency_ms, estimated_cost_usd, passed, judge_mode
                        ) VALUES (
                            :id, :model_name, :prompt_version, :source,
                            :overall_score, :faithfulness, :answer_relevance,
                            :total_latency_ms, :estimated_cost_usd, :passed, :judge_mode
                        ) ON CONFLICT (eval_id) DO NOTHING
                        """
                    ),
                    row,
                )
        except Exception as exc:
            log_event("storage.yugabyte_mirror_failed", level="WARNING", error=str(exc))

    def get_eval(self, eval_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.eval_results).where(self.eval_results.c.id == eval_id)
            ).mappings().first()
            return self._format_eval(dict(row)) if row else None

    def list_evals(
        self,
        limit: int = 50,
        source: str | None = None,
        model_name: str | None = None,
        passed: bool | None = None,
    ) -> list[dict[str, Any]]:
        stmt = select(self.eval_results).order_by(desc(self.eval_results.c.created_at))
        if source:
            stmt = stmt.where(self.eval_results.c.source == source)
        if model_name:
            stmt = stmt.where(self.eval_results.c.model_name == model_name)
        if passed is not None:
            stmt = stmt.where(self.eval_results.c.passed == passed)
        stmt = stmt.limit(max(1, min(limit, 500)))
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
            return [self._format_eval(dict(r)) for r in rows]

    @staticmethod
    def _format_eval(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["id"],
            "created_at": str(row["created_at"]),
            "source": row["source"],
            "model_name": row["model_name"],
            "prompt_version": row["prompt_version"],
            "dataset_id": row.get("dataset_id"),
            "case_id": row.get("case_id"),
            "prompt": row["prompt"],
            "response": row["response"],
            "contexts": _jload(row.get("contexts_json"), []),
            "expected_answer": row.get("expected_answer", ""),
            "exact_match": round(float(row["exact_match"]), 4),
            "token_f1": round(float(row["token_f1"]), 4),
            "json_valid": float(row["json_valid"]) if row.get("json_valid") is not None else None,
            "schema_valid": float(row["schema_valid"]) if row.get("schema_valid") is not None else None,
            "ttft_ms": round(float(row["ttft_ms"]), 2),
            "total_latency_ms": round(float(row["total_latency_ms"]), 2),
            "prompt_tokens": int(row["prompt_tokens"]),
            "completion_tokens": int(row["completion_tokens"]),
            "estimated_cost_usd": round(float(row["estimated_cost_usd"]), 6),
            "faithfulness": round(float(row["faithfulness"]), 4),
            "answer_relevance": round(float(row["answer_relevance"]), 4),
            "context_precision": round(float(row["context_precision"]), 4),
            "context_recall": round(float(row["context_recall"]), 4),
            "overall_score": round(float(row["overall_score"]), 4),
            "passed": bool(row["passed"]),
            "judge_mode": row["judge_mode"],
            "details": _jload(row.get("details_json"), {}),
        }

    # --- Pairwise A/B Runs ---
    def save_ab_run(self, run: dict[str, Any]) -> dict[str, Any]:
        rid = run.get("id") or f"ab-{uuid.uuid4().hex[:10]}"
        now = _utcnow()
        row = {
            "id": rid,
            "dataset_id": str(run["dataset_id"]),
            "variant_a_name": str(run["variant_a_name"]),
            "variant_b_name": str(run["variant_b_name"]),
            "variant_a_model": str(run["variant_a_model"]),
            "variant_b_model": str(run["variant_b_model"]),
            "total_cases": int(run["total_cases"]),
            "a_wins": int(run["a_wins"]),
            "b_wins": int(run["b_wins"]),
            "ties": int(run["ties"]),
            "b_win_rate": float(run["b_win_rate"]),
            "mean_score_a": float(run["mean_score_a"]),
            "mean_score_b": float(run["mean_score_b"]),
            "mean_delta": float(run["mean_delta"]),
            "ci_low": float(run["ci_low"]),
            "ci_high": float(run["ci_high"]),
            "p_value": float(run["p_value"]),
            "statistically_significant": bool(run["statistically_significant"]),
            "recommendation": str(run["recommendation"]),
            "minio_report_key": str(run.get("minio_report_key", "")),
            "summary_json": _jdump(run.get("summary", {})),
            "created_at": now,
        }
        with self._lock, self.engine.begin() as conn:
            conn.execute(self.ab_runs.insert().values(**row))
        if self.yb_engine is not None:
            try:
                with self.yb_engine.begin() as conn:
                    conn.execute(
                        text(
                            """
                            INSERT INTO ab_promotion_ledger (
                                run_id, dataset_id, variant_a_name, variant_b_name,
                                b_win_rate, mean_delta, p_value, recommendation
                            ) VALUES (
                                :id, :dataset_id, :variant_a_name, :variant_b_name,
                                :b_win_rate, :mean_delta, :p_value, :recommendation
                            ) ON CONFLICT (run_id) DO NOTHING
                            """
                        ),
                        row,
                    )
            except Exception:
                pass
        return self._format_ab(row)

    def list_ab_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(self.ab_runs).order_by(desc(self.ab_runs.c.created_at)).limit(limit)
            ).mappings().all()
            return [self._format_ab(dict(r)) for r in rows]

    def get_ab_run(self, run_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.ab_runs).where(self.ab_runs.c.id == run_id)
            ).mappings().first()
            return self._format_ab(dict(row)) if row else None

    @staticmethod
    def _format_ab(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["id"],
            "dataset_id": row["dataset_id"],
            "variant_a_name": row["variant_a_name"],
            "variant_b_name": row["variant_b_name"],
            "variant_a_model": row["variant_a_model"],
            "variant_b_model": row["variant_b_model"],
            "total_cases": int(row["total_cases"]),
            "a_wins": int(row["a_wins"]),
            "b_wins": int(row["b_wins"]),
            "ties": int(row["ties"]),
            "b_win_rate": round(float(row["b_win_rate"]), 4),
            "mean_score_a": round(float(row["mean_score_a"]), 4),
            "mean_score_b": round(float(row["mean_score_b"]), 4),
            "mean_delta": round(float(row["mean_delta"]), 4),
            "ci_low": round(float(row["ci_low"]), 4),
            "ci_high": round(float(row["ci_high"]), 4),
            "p_value": round(float(row["p_value"]), 6),
            "statistically_significant": bool(row["statistically_significant"]),
            "recommendation": row["recommendation"],
            "minio_report_key": row["minio_report_key"],
            "summary": _jload(row.get("summary_json"), {}),
            "created_at": str(row["created_at"]),
        }

    # --- Drift Alerts ---
    def save_drift_alert(self, alert: dict[str, Any]) -> dict[str, Any]:
        aid = alert.get("id") or f"drift-{uuid.uuid4().hex[:10]}"
        now = _utcnow()
        row = {
            "id": aid,
            "metric": str(alert["metric"]),
            "severity": str(alert["severity"]),
            "baseline_value": float(alert["baseline_value"]),
            "recent_value": float(alert["recent_value"]),
            "delta": float(alert["delta"]),
            "pct_change": float(alert["pct_change"]),
            "z_score": float(alert.get("z_score", 0.0)),
            "message": str(alert["message"]),
            "status": str(alert.get("status", "open")),
            "created_at": now,
            "acknowledged_at": None,
        }
        with self._lock, self.engine.begin() as conn:
            conn.execute(self.drift_alerts.insert().values(**row))
        return self._format_alert(row)

    def list_drift_alerts(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        stmt = select(self.drift_alerts).order_by(desc(self.drift_alerts.c.created_at))
        if status:
            stmt = stmt.where(self.drift_alerts.c.status == status)
        stmt = stmt.limit(limit)
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
            return [self._format_alert(dict(r)) for r in rows]

    def acknowledge_drift_alert(self, alert_id: str) -> dict[str, Any] | None:
        now = _utcnow()
        with self._lock, self.engine.begin() as conn:
            res = conn.execute(
                self.drift_alerts.update()
                .where(self.drift_alerts.c.id == alert_id)
                .values(status="acknowledged", acknowledged_at=now)
            )
            if res.rowcount == 0:
                return None
            row = conn.execute(
                select(self.drift_alerts).where(self.drift_alerts.c.id == alert_id)
            ).mappings().first()
            return self._format_alert(dict(row)) if row else None

    @staticmethod
    def _format_alert(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["id"],
            "metric": row["metric"],
            "severity": row["severity"],
            "baseline_value": round(float(row["baseline_value"]), 4),
            "recent_value": round(float(row["recent_value"]), 4),
            "delta": round(float(row["delta"]), 4),
            "pct_change": round(float(row["pct_change"]), 2),
            "z_score": round(float(row["z_score"]), 3),
            "message": row["message"],
            "status": row["status"],
            "created_at": str(row["created_at"]),
            "acknowledged_at": str(row["acknowledged_at"]) if row.get("acknowledged_at") else None,
        }

    # --- LLM Adaptations ---
    def save_adaptation(self, rec: dict[str, Any]) -> None:
        try:
            with self._lock, self.engine.begin() as conn:
                conn.execute(
                    self.llm_adaptations.insert().values(
                        id=f"adp-{uuid.uuid4().hex[:10]}",
                        parameter=str(rec.get("parameter", "")),
                        previous_value=str(rec.get("previous_value", "")),
                        new_value=str(rec.get("new_value", "")),
                        reason=str(rec.get("reason", "")),
                        active_base_url=str(rec.get("active_base_url", "")),
                        active_model=str(rec.get("active_model", "")),
                        created_at=_utcnow(),
                    )
                )
        except Exception:
            pass

    def list_adaptations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(self.llm_adaptations)
                .order_by(desc(self.llm_adaptations.c.created_at))
                .limit(limit)
            ).mappings().all()
            out = []
            for r in rows:
                d = dict(r)
                d["created_at"] = str(d["created_at"])
                out.append(d)
            return out

    # --- Analytics & Time-Series ---
    def summary_stats(self) -> dict[str, Any]:
        evals = self.list_evals(limit=500)
        datasets = self.list_datasets()
        ab_runs = self.list_ab_runs(limit=50)
        open_alerts = self.list_drift_alerts(status="open", limit=100)

        if not evals:
            return {
                "total_evaluations": 0,
                "pass_rate": 0.0,
                "mean_overall_score": 0.0,
                "mean_faithfulness": 0.0,
                "mean_answer_relevance": 0.0,
                "mean_context_precision": 0.0,
                "mean_context_recall": 0.0,
                "json_validity_rate": 1.0,
                "avg_ttft_ms": 0.0,
                "p95_latency_ms": 0.0,
                "total_cost_usd": 0.0,
                "dataset_count": len(datasets),
                "total_golden_cases": sum(int(d["case_count"]) for d in datasets),
                "ab_run_count": len(ab_runs),
                "open_drift_alerts": len(open_alerts),
                "model_breakdown": [],
            }

        n = len(evals)
        latencies = sorted(float(e["total_latency_ms"]) for e in evals)
        p95_idx = min(n - 1, int(0.95 * n))
        json_checks = [float(e["json_valid"]) for e in evals if e["json_valid"] is not None]

        by_model: dict[str, list[dict[str, Any]]] = {}
        for e in evals:
            by_model.setdefault(e["model_name"], []).append(e)

        model_breakdown = []
        for m, items in sorted(by_model.items()):
            cnt = len(items)
            model_breakdown.append(
                {
                    "model_name": m,
                    "count": cnt,
                    "mean_score": round(sum(x["overall_score"] for x in items) / cnt, 4),
                    "mean_faithfulness": round(sum(x["faithfulness"] for x in items) / cnt, 4),
                    "avg_latency_ms": round(sum(x["total_latency_ms"] for x in items) / cnt, 2),
                    "cost_usd": round(sum(x["estimated_cost_usd"] for x in items), 6),
                    "pass_rate": round(sum(1 for x in items if x["passed"]) / cnt, 4),
                }
            )

        return {
            "total_evaluations": n,
            "pass_rate": round(sum(1 for e in evals if e["passed"]) / n, 4),
            "mean_overall_score": round(sum(e["overall_score"] for e in evals) / n, 4),
            "mean_faithfulness": round(sum(e["faithfulness"] for e in evals) / n, 4),
            "mean_answer_relevance": round(sum(e["answer_relevance"] for e in evals) / n, 4),
            "mean_context_precision": round(sum(e["context_precision"] for e in evals) / n, 4),
            "mean_context_recall": round(sum(e["context_recall"] for e in evals) / n, 4),
            "json_validity_rate": round(sum(json_checks) / len(json_checks), 4) if json_checks else 1.0,
            "avg_ttft_ms": round(sum(e["ttft_ms"] for e in evals) / n, 2),
            "p95_latency_ms": round(latencies[p95_idx], 2),
            "total_cost_usd": round(sum(e["estimated_cost_usd"] for e in evals), 6),
            "dataset_count": len(datasets),
            "total_golden_cases": sum(int(d["case_count"]) for d in datasets),
            "ab_run_count": len(ab_runs),
            "open_drift_alerts": len(open_alerts),
            "model_breakdown": model_breakdown,
        }

    def timeseries(self, bucket_minutes: int = 1, max_points: int = 40) -> list[dict[str, Any]]:
        """Return chronological score/latency/cost points grouped in simple buckets."""
        evals = list(reversed(self.list_evals(limit=300)))
        if not evals:
            return []
        if len(evals) <= max_points:
            # Show sequence-indexed points so even rapid demo bursts form crisp charts
            return [
                {
                    "label": f"#{i+1}",
                    "timestamp": e["created_at"],
                    "overall_score": e["overall_score"],
                    "faithfulness": e["faithfulness"],
                    "answer_relevance": e["answer_relevance"],
                    "ttft_ms": e["ttft_ms"],
                    "total_latency_ms": e["total_latency_ms"],
                    "estimated_cost_usd": e["estimated_cost_usd"],
                    "source": e["source"],
                    "model_name": e["model_name"],
                }
                for i, e in enumerate(evals[-max_points:])
            ]

        step = max(1, len(evals) // max_points)
        points: list[dict[str, Any]] = []
        for idx in range(0, len(evals), step):
            chunk = evals[idx : idx + step]
            c = len(chunk)
            points.append(
                {
                    "label": f"B{len(points)+1}",
                    "timestamp": chunk[-1]["created_at"],
                    "overall_score": round(sum(x["overall_score"] for x in chunk) / c, 4),
                    "faithfulness": round(sum(x["faithfulness"] for x in chunk) / c, 4),
                    "answer_relevance": round(sum(x["answer_relevance"] for x in chunk) / c, 4),
                    "ttft_ms": round(sum(x["ttft_ms"] for x in chunk) / c, 2),
                    "total_latency_ms": round(sum(x["total_latency_ms"] for x in chunk) / c, 2),
                    "estimated_cost_usd": round(sum(x["estimated_cost_usd"] for x in chunk), 6),
                    "source": chunk[-1]["source"],
                    "model_name": chunk[-1]["model_name"],
                }
            )
        return points[-max_points:]

    def get_failed_or_edge_evals(self, threshold: float = 0.72, limit: int = 20) -> list[dict[str, Any]]:
        evals = self.list_evals(limit=200)
        flagged = [
            e
            for e in evals
            if (not e["passed"]) or e["overall_score"] < threshold or e["faithfulness"] < threshold
        ]
        return flagged[:limit]

    def seed_backdated_check(self) -> int:
        with self.engine.connect() as conn:
            return int(conn.execute(select(func.count()).select_from(self.eval_results)).scalar_one())

    def status(self) -> dict[str, Any]:
        cutoff = _utcnow() - timedelta(days=30)
        with self.engine.connect() as conn:
            eval_count = int(conn.execute(select(func.count()).select_from(self.eval_results)).scalar_one())
            ds_count = int(conn.execute(select(func.count()).select_from(self.golden_datasets)).scalar_one())
        return {
            "backend": self.backend,
            "timescale_hypertable": self.timescale_hypertable,
            "yugabyte_mirror_connected": self.yugabyte_connected,
            "eval_count": eval_count,
            "dataset_count": ds_count,
            "window_hint": str(cutoff.date()),
        }
