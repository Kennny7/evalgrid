"""Runtime container wiring all EvalGrid subsystems for API, CLI, and async worker."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import httpx

from evalgrid.auth import hash_password
from evalgrid.config import Settings, get_settings
from evalgrid.datasets.drift_monitor import evaluate_drift
from evalgrid.datasets.public_loader import seed_all_demo_data
from evalgrid.llm.adapter import DynamicLLMAdapter
from evalgrid.logging_setup import configure_logging, log_event
from evalgrid.scoring.pipeline import EvaluationPipeline
from evalgrid.storage.cache import CacheStore
from evalgrid.storage.database import DatabaseRepository
from evalgrid.storage.embeddings import EmbeddingService
from evalgrid.storage.object_store import ObjectStore
from evalgrid.storage.queue_stream import TrafficStreamQueue
from evalgrid.storage.vector_index import VectorIndex
from evalgrid.telemetry import LangfuseTracer


@dataclass
class EvalGridRuntime:
    settings: Settings
    db: DatabaseRepository
    embeddings: EmbeddingService
    vector_index: VectorIndex
    object_store: ObjectStore
    cache: CacheStore
    queue: TrafficStreamQueue
    llm: DynamicLLMAdapter
    tracer: LangfuseTracer
    pipeline: EvaluationPipeline
    _worker_stop: threading.Event | None = None
    _worker_thread: threading.Thread | None = None

    def ensure_default_users(self) -> None:
        if not self.db.get_user_by_email(self.settings.admin_email):
            self.db.create_user(
                email=self.settings.admin_email,
                full_name="EvalGrid Administrator",
                password_hash=hash_password(self.settings.admin_password),
                role="admin",
            )
        if not self.db.get_user_by_email(self.settings.viewer_email):
            self.db.create_user(
                email=self.settings.viewer_email,
                full_name="Demo Reviewer",
                password_hash=hash_password(self.settings.viewer_password),
                role="viewer",
            )

    def process_queue_once(self, max_items: int = 10) -> int:
        """Drain up to max_items from Redis Streams / async queue and score them."""
        batch = self.queue.read_batch(max_items=max_items, block_ms=100)
        processed = 0
        for msg_id, payload in batch:
            try:
                payload.setdefault("source", "live_stream")
                payload.setdefault("persist", True)
                self.pipeline.run(payload)
                self.queue.ack(msg_id)
                processed += 1
            except Exception as exc:
                log_event("worker.item_failed", level="WARNING", msg_id=msg_id, error=str(exc))
                self.queue.ack(msg_id)
        if processed > 0:
            self.cache.invalidate_prefix("dashboard:")
            evaluate_drift(self.settings, self.db, persist_alerts=True)
        return processed

    def start_in_process_worker(self) -> None:
        if not self.settings.evalgrid_enable_in_process_worker:
            return
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        stop_event = threading.Event()
        self._worker_stop = stop_event

        def _loop() -> None:
            log_event("worker.in_process_started", queue_backend=self.queue.backend)
            while not stop_event.is_set():
                try:
                    n = self.process_queue_once(max_items=8)
                    if n == 0:
                        time.sleep(0.35)
                except Exception as exc:
                    log_event("worker.loop_error", level="WARNING", error=str(exc))
                    time.sleep(1.0)
            log_event("worker.in_process_stopped")

        t = threading.Thread(target=_loop, name="evalgrid-async-grader", daemon=True)
        t.start()
        self._worker_thread = t

    def stop_in_process_worker(self) -> None:
        if self._worker_stop is not None:
            self._worker_stop.set()

    def integrations_status(self) -> dict[str, Any]:
        companions: dict[str, Any] = {}
        for name, url in (
            ("veriloop", f"{self.settings.veriloop_base_url.rstrip('/')}/health"),
            ("schemapulse", f"{self.settings.schemapulse_base_url.rstrip('/')}/health"),
        ):
            reachable = False
            try:
                with httpx.Client(timeout=0.9) as client:
                    r = client.get(url)
                    reachable = r.status_code < 400
            except Exception:
                reachable = False
            companions[name] = {"url": url, "reachable": reachable}

        return {
            "mode": self.settings.evalgrid_backend_mode,
            "database": self.db.status(),
            "cache": self.cache.status(),
            "queue": self.queue.status(),
            "vector_index": self.vector_index.status(),
            "object_store": self.object_store.status(),
            "embeddings": self.embeddings.status(),
            "langfuse_enabled": self.tracer.enabled,
            "logstash_configured": bool(self.settings.logstash_http_url),
            "companions": companions,
        }


def build_runtime(
    settings: Settings | None = None,
    auto_seed: bool = False,
    probe_llm: bool = True,
) -> EvalGridRuntime:
    """Instantiate and wire all EvalGrid subsystems."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    configure_logging(
        level=cfg.log_level,
        log_file_path=cfg.log_file_path,
        logstash_http_url=cfg.logstash_http_url,
    )

    db = DatabaseRepository(cfg)
    embeddings = EmbeddingService(cfg)
    vector_index = VectorIndex(cfg, embeddings)
    object_store = ObjectStore(cfg)
    cache = CacheStore(cfg)
    queue = TrafficStreamQueue(cfg)
    llm = DynamicLLMAdapter(cfg, persist_hook=db.save_adaptation)
    tracer = LangfuseTracer(cfg)
    pipeline = EvaluationPipeline(cfg, db, embeddings, llm, tracer)

    rt = EvalGridRuntime(
        settings=cfg,
        db=db,
        embeddings=embeddings,
        vector_index=vector_index,
        object_store=object_store,
        cache=cache,
        queue=queue,
        llm=llm,
        tracer=tracer,
        pipeline=pipeline,
    )
    rt.ensure_default_users()

    if probe_llm:
        llm.probe(force=True, probe_timeout=2.0)

    if auto_seed:
        datasets = db.list_datasets()
        if not datasets:
            seed_all_demo_data(cfg, db, object_store, vector_index, pipeline, force_download=False)
        elif vector_index.status()["indexed_count"] == 0:
            for ds in datasets:
                for case in db.list_cases(ds["id"], limit=200):
                    vector_index.upsert(case["id"], ds["id"], case["prompt"])
            vector_index.flush()

    log_event(
        "runtime.initialized",
        mode=cfg.evalgrid_backend_mode,
        db_backend=db.backend,
        queue_backend=queue.backend,
        vector_backend=vector_index.backend,
        object_backend=object_store.backend,
        llm_status=llm.profile.status,
        llm_model=llm.profile.active_model,
    )
    return rt
