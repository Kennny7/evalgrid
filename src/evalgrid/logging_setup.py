"""Structured JSON logging with ring buffer and optional Logstash HTTP shipping."""

from __future__ import annotations

import json
import logging
import sys
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

_LOCK = threading.Lock()
_RING_BUFFER: deque[dict[str, Any]] = deque(maxlen=600)
_LOG_FILE_PATH: Path | None = None
_LOGSTASH_URL: str = ""
_CONFIGURED = False


def configure_logging(
    level: str = "INFO",
    log_file_path: str = "./logs/evalgrid.jsonl",
    logstash_http_url: str = "",
) -> None:
    """Initialize structured JSONL logging, stdout output, and optional ELK shipping."""
    global _LOG_FILE_PATH, _LOGSTASH_URL, _CONFIGURED
    with _LOCK:
        _LOG_FILE_PATH = Path(log_file_path)
        _LOG_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _LOGSTASH_URL = logstash_http_url.strip()

        root = logging.getLogger("evalgrid")
        root.setLevel(getattr(logging, level.upper(), logging.INFO))
        if not root.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(logging.Formatter("%(message)s"))
            root.addHandler(handler)
            root.propagate = False
        _CONFIGURED = True


def _ship_logstash(record: dict[str, Any], url: str) -> None:
    try:
        with httpx.Client(timeout=1.5) as client:
            client.post(url, json=record)
    except Exception:
        # Logging must never break application flow
        pass


def log_event(event: str, level: str = "INFO", **fields: Any) -> dict[str, Any]:
    """Emit a structured JSON event to stdout, JSONL file, ring buffer, and optional Logstash."""
    if not _CONFIGURED:
        configure_logging()

    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "service": "evalgrid",
        "level": level.upper(),
        "event": event,
        **fields,
    }
    serialized = json.dumps(record, default=str, ensure_ascii=False)

    with _LOCK:
        _RING_BUFFER.appendleft(record)
        log_file = _LOG_FILE_PATH
        logstash_url = _LOGSTASH_URL

    if log_file is not None:
        try:
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(serialized + "\n")
        except Exception:
            pass

    logger = logging.getLogger("evalgrid")
    lvl = getattr(logging, level.upper(), logging.INFO)
    logger.log(lvl, serialized)

    if logstash_url:
        threading.Thread(target=_ship_logstash, args=(record, logstash_url), daemon=True).start()

    return record


def get_recent_logs(
    limit: int = 100,
    event_filter: str | None = None,
    level_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Return newest structured log records from the in-memory ring buffer."""
    with _LOCK:
        items = list(_RING_BUFFER)

    if event_filter:
        ef = event_filter.strip().lower()
        items = [r for r in items if ef in str(r.get("event", "")).lower()]
    if level_filter:
        lf = level_filter.strip().upper()
        items = [r for r in items if str(r.get("level", "")).upper() == lf]

    return items[: max(1, min(limit, 500))]
