"""Standalone async Redis Streams grading worker for horizontal scaling."""

from __future__ import annotations

import signal
import time

from evalgrid.config import get_settings
from evalgrid.logging_setup import log_event
from evalgrid.runtime import build_runtime


def run_worker_forever(poll_sleep_seconds: float = 0.25) -> None:
    """Consume live LLM traffic events from Redis Streams and grade asynchronously."""
    settings = get_settings()
    settings.evalgrid_enable_in_process_worker = False
    rt = build_runtime(settings=settings, auto_seed=False, probe_llm=True)
    running = True

    def _handle_stop(signum: int, _frame: object) -> None:
        nonlocal running
        log_event("worker.signal_received", signal=signum)
        running = False

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    log_event(
        "worker.started",
        queue_backend=rt.queue.backend,
        stream_key=rt.queue.stream_key,
        consumer_group=rt.queue.consumer_group,
        consumer_name=rt.queue.consumer_name,
    )
    while running:
        try:
            count = rt.process_queue_once(max_items=16)
            if count == 0:
                time.sleep(poll_sleep_seconds)
        except Exception as exc:
            log_event("worker.error", level="ERROR", error=str(exc))
            time.sleep(1.5)
    log_event("worker.stopped")
