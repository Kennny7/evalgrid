"""Redis TTL cache with in-memory fallback for dashboard and drift summary reads."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

from evalgrid.config import Settings
from evalgrid.logging_setup import log_event


class CacheStore:
    """Thin JSON cache backed by Redis or an in-process dictionary."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ttl = settings.cache_ttl_seconds
        self.backend = "in_memory"
        self._redis: Any = None
        self._mem: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()

        if settings.is_production:
            self._init_redis()

    def _init_redis(self) -> None:
        try:
            import redis

            client = redis.from_url(self.settings.redis_url, decode_responses=True, socket_timeout=2.0)
            client.ping()
            self._redis = client
            self.backend = "redis"
            log_event("storage.redis_cache_connected", url=self.settings.redis_url)
        except Exception as exc:
            log_event("storage.redis_cache_fallback", level="WARNING", error=str(exc))
            self._redis = None
            self.backend = "in_memory"

    def get(self, key: str) -> Any | None:
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        with self._lock:
            item = self._mem.get(key)
            if not item:
                return None
            exp, raw = item
            if exp < time.monotonic():
                self._mem.pop(key, None)
                return None
            return json.loads(raw)

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        raw = json.dumps(value, default=str)
        ttl = self.ttl if ttl_seconds is None else ttl_seconds
        if self._redis is not None:
            try:
                self._redis.setex(key, ttl, raw)
                return
            except Exception:
                pass
        with self._lock:
            self._mem[key] = (time.monotonic() + ttl, raw)

    def invalidate_prefix(self, prefix: str) -> None:
        if self._redis is not None:
            try:
                keys = list(self._redis.scan_iter(match=f"{prefix}*"))
                if keys:
                    self._redis.delete(*keys)
            except Exception:
                pass
        with self._lock:
            for k in [k for k in self._mem if k.startswith(prefix)]:
                self._mem.pop(k, None)

    def status(self) -> dict[str, Any]:
        return {"backend": self.backend, "ttl_seconds": self.ttl}
