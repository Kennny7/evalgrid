"""MinIO S3-compatible object store with local filesystem fallback."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

from evalgrid.config import Settings
from evalgrid.logging_setup import log_event


class ObjectStore:
    """Stores golden dataset snapshots, raw benchmark data, and pairwise A/B reports."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.bucket = settings.minio_bucket
        self.local_dir = Path(settings.local_object_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self._client: Any = None
        self.backend = "local_disk"

        if settings.is_production:
            self._init_minio()

    def _init_minio(self) -> None:
        try:
            from minio import Minio

            client = Minio(
                self.settings.minio_endpoint,
                access_key=self.settings.minio_access_key,
                secret_key=self.settings.minio_secret_key,
                secure=self.settings.minio_secure,
            )
            if not client.bucket_exists(self.bucket):
                client.make_bucket(self.bucket)
            self._client = client
            self.backend = "minio"
            log_event("storage.minio_connected", endpoint=self.settings.minio_endpoint, bucket=self.bucket)
        except Exception as exc:
            log_event("storage.minio_fallback", level="WARNING", error=str(exc))
            self._client = None
            self.backend = "local_disk"

    def put_json(self, key: str, payload: Any) -> str:
        raw = json.dumps(payload, indent=2, default=str).encode("utf-8")
        if self._client is not None:
            try:
                self._client.put_object(
                    self.bucket,
                    key,
                    data=BytesIO(raw),
                    length=len(raw),
                    content_type="application/json",
                )
                return f"s3://{self.bucket}/{key}"
            except Exception as exc:
                log_event("storage.minio_put_failed", level="WARNING", key=key, error=str(exc))

        target = self.local_dir / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        return f"local://{target.as_posix()}"

    def get_json(self, key: str) -> Any | None:
        if self._client is not None:
            try:
                resp = self._client.get_object(self.bucket, key)
                try:
                    return json.loads(resp.read().decode("utf-8"))
                finally:
                    resp.close()
                    resp.release_conn()
            except Exception:
                pass
        target = self.local_dir / key
        if target.exists():
            return json.loads(target.read_text(encoding="utf-8"))
        return None

    def list_keys(self, prefix: str = "") -> list[str]:
        if self._client is not None:
            try:
                return [obj.object_name for obj in self._client.list_objects(self.bucket, prefix=prefix, recursive=True)]
            except Exception:
                pass
        results: list[str] = []
        if self.local_dir.exists():
            for p in self.local_dir.rglob("*"):
                if p.is_file():
                    rel = p.relative_to(self.local_dir).as_posix()
                    if rel.startswith(prefix):
                        results.append(rel)
        return sorted(results)

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "bucket": self.bucket,
            "endpoint": self.settings.minio_endpoint if self.backend == "minio" else str(self.local_dir),
            "object_count": len(self.list_keys()),
        }
