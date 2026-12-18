"""Redis Streams async live-traffic grading queue with thread-safe local fallback."""

from __future__ import annotations

import json
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any

from evalgrid.config import Settings
from evalgrid.logging_setup import log_event
from evalgrid.telemetry import STREAM_QUEUE_DEPTH


class TrafficStreamQueue:
    """Decouples live production LLM traffic ingestion from background scoring."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.stream_key = settings.redis_stream_key
        self.consumer_group = settings.redis_consumer_group
        self.consumer_name = settings.redis_consumer_name
        self.backend = "in_process_deque"
        self._redis: Any = None
        self._lock = threading.Lock()
        self._local_queue: deque[tuple[str, dict[str, Any]]] = deque(maxlen=5000)
        self.total_enqueued = 0
        self.total_processed = 0

        if settings.is_production:
            self._init_redis()

    def _init_redis(self) -> None:
        try:
            import redis

            client = redis.from_url(self.settings.redis_url, decode_responses=True, socket_timeout=2.5)
            client.ping()
            try:
                client.xgroup_create(self.stream_key, self.consumer_group, id="0", mkstream=True)
            except Exception:
                # BUSYGROUP means consumer group already exists
                pass
            self._redis = client
            self.backend = "redis_streams"
            log_event(
                "queue.redis_streams_connected",
                stream_key=self.stream_key,
                consumer_group=self.consumer_group,
            )
        except Exception as exc:
            log_event("queue.redis_streams_fallback", level="WARNING", error=str(exc))
            self._redis = None
            self.backend = "in_process_deque"

    def enqueue(self, payload: dict[str, Any]) -> str:
        """Non-blocking enqueue returning a stream message id."""
        envelope = {
            **payload,
            "enqueued_at": datetime.now(timezone.utc).isoformat(),
        }
        msg_id = ""
        if self._redis is not None:
            try:
                msg_id = str(self._redis.xadd(self.stream_key, {"payload": json.dumps(envelope)}))
            except Exception as exc:
                log_event("queue.redis_xadd_failed", level="WARNING", error=str(exc))
        if not msg_id:
            msg_id = f"local-{uuid.uuid4().hex[:12]}"
            with self._lock:
                self._local_queue.append((msg_id, envelope))

        self.total_enqueued += 1
        STREAM_QUEUE_DEPTH.set(self.depth())
        return msg_id

    def read_batch(self, max_items: int = 10, block_ms: int = 250) -> list[tuple[str, dict[str, Any]]]:
        """Fetch up to max_items queued traffic payloads for grading."""
        if self._redis is not None:
            try:
                resp = self._redis.xreadgroup(
                    groupname=self.consumer_group,
                    consumername=self.consumer_name,
                    streams={self.stream_key: ">"},
                    count=max_items,
                    block=block_ms,
                )
                items: list[tuple[str, dict[str, Any]]] = []
                for _stream, messages in resp or []:
                    for msg_id, fields in messages:
                        raw = fields.get("payload", "{}")
                        items.append((str(msg_id), json.loads(raw)))
                STREAM_QUEUE_DEPTH.set(self.depth())
                return items
            except Exception as exc:
                log_event("queue.redis_xreadgroup_failed", level="WARNING", error=str(exc))

        items = []
        with self._lock:
            while self._local_queue and len(items) < max_items:
                items.append(self._local_queue.popleft())
        STREAM_QUEUE_DEPTH.set(self.depth())
        return items

    def ack(self, msg_id: str) -> None:
        self.total_processed += 1
        if self._redis is not None and not msg_id.startswith("local-"):
            try:
                self._redis.xack(self.stream_key, self.consumer_group, msg_id)
            except Exception:
                pass
        STREAM_QUEUE_DEPTH.set(self.depth())

    def depth(self) -> int:
        if self._redis is not None:
            try:
                pending_info = self._redis.xpending(self.stream_key, self.consumer_group)
                pending = int(pending_info["pending"]) if isinstance(pending_info, dict) else 0
                length = int(self._redis.xlen(self.stream_key))
                return max(pending, length) if pending > 0 else 0
            except Exception:
                pass
        with self._lock:
            return len(self._local_queue)

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "stream_key": self.stream_key,
            "consumer_group": self.consumer_group,
            "depth": self.depth(),
            "total_enqueued": self.total_enqueued,
            "total_processed": self.total_processed,
        }
