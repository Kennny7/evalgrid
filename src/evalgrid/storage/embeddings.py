"""Embedding provider (Ollama / OpenAI-compatible) with deterministic hash fallback."""

from __future__ import annotations

import hashlib
import math
import re

import httpx
import numpy as np

from evalgrid.config import Settings
from evalgrid.logging_setup import log_event

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class EmbeddingService:
    """Produces normalized float vectors for semantic scoring and Milvus indexing."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.dim = settings.embedding_dim
        self.provider = settings.embedding_provider.strip().lower()
        self._remote_available: bool | None = None
        self._cache: dict[str, list[float]] = {}

    def embed(self, text: str) -> list[float]:
        """Embed a single string with small in-memory memoization."""
        key = text.strip()
        if not key:
            return [0.0] * self.dim
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        vec: list[float] | None = None
        if self.provider == "ollama" and self._remote_available is not False:
            vec = self._embed_ollama(key)
        elif self.provider == "openai" and self._remote_available is not False:
            vec = self._embed_openai(key)

        if vec is None:
            vec = self._embed_hash(key)
        elif len(vec) != self.dim:
            self.dim = len(vec)

        if len(self._cache) < 2048:
            self._cache[key] = vec
        return vec

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]

    @staticmethod
    def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        a = np.asarray(vec_a, dtype=np.float32)
        b = np.asarray(vec_b, dtype=np.float32)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom <= 1e-8:
            return 0.0
        return float(np.dot(a, b) / denom)

    def _embed_ollama(self, text: str) -> list[float] | None:
        url = f"{self.settings.embedding_base_url.rstrip('/')}/api/embeddings"
        try:
            with httpx.Client(timeout=3.0) as client:
                r = client.post(
                    url,
                    json={"model": self.settings.embedding_model, "prompt": text[:4000]},
                )
                r.raise_for_status()
                emb = r.json().get("embedding")
                if isinstance(emb, list) and emb:
                    self._remote_available = True
                    return [float(x) for x in emb]
        except Exception as exc:
            if self._remote_available is not False:
                log_event(
                    "embeddings.fallback_to_hash",
                    level="WARNING",
                    provider="ollama",
                    error=str(exc),
                )
            self._remote_available = False
        return None

    def _embed_openai(self, text: str) -> list[float] | None:
        url = f"{self.settings.embedding_base_url.rstrip('/')}/embeddings"
        headers = {"Content-Type": "application/json"}
        if self.settings.embedding_api_key:
            headers["Authorization"] = f"Bearer {self.settings.embedding_api_key}"
        try:
            with httpx.Client(timeout=4.0) as client:
                r = client.post(
                    url,
                    headers=headers,
                    json={"model": self.settings.embedding_model, "input": text[:4000]},
                )
                r.raise_for_status()
                data = r.json().get("data") or []
                if data and isinstance(data[0].get("embedding"), list):
                    self._remote_available = True
                    return [float(x) for x in data[0]["embedding"]]
        except Exception as exc:
            if self._remote_available is not False:
                log_event(
                    "embeddings.fallback_to_hash",
                    level="WARNING",
                    provider="openai",
                    error=str(exc),
                )
            self._remote_available = False
        return None

    def _embed_hash(self, text: str) -> list[float]:
        """Deterministic signed feature-hashing embedding (offline/CI safe)."""
        vec = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec
        # Include word unigrams and bigrams for better topical signal
        features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def status(self) -> dict[str, object]:
        mode = "remote" if self._remote_available is True else "hash_fallback"
        if self.provider == "hash":
            mode = "hash"
        elif self._remote_available is None:
            mode = "unprobed"
        return {
            "provider": self.provider,
            "model": self.settings.embedding_model,
            "dim": self.dim,
            "mode": mode,
        }
