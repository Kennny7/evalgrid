"""Milvus standalone vector index with local NumPy cosine fallback."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from evalgrid.config import Settings
from evalgrid.logging_setup import log_event
from evalgrid.storage.embeddings import EmbeddingService


class VectorIndex:
    """Indexes golden dataset prompts and edge cases for semantic dedup and lookup."""

    def __init__(self, settings: Settings, embeddings: EmbeddingService) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.collection_name = settings.milvus_collection
        self.backend = "local_cosine"
        self._lock = threading.Lock()
        self._local_records: dict[str, dict[str, Any]] = {}
        self._milvus_col: Any = None
        self._milvus_alias = f"evalgrid_{id(self)}"

        if settings.should_init_milvus:
            self._init_milvus()

    def _init_milvus(self) -> None:
        try:
            from pymilvus import (
                Collection,
                CollectionSchema,
                DataType,
                FieldSchema,
                connections,
                utility,
            )

            connections.connect(
                alias=self._milvus_alias,
                host=self.settings.milvus_host,
                port=str(self.settings.milvus_port),
                timeout=3.0,
            )
            if not utility.has_collection(self.collection_name, using=self._milvus_alias):
                fields = [
                    FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=128, is_primary=True),
                    FieldSchema(name="dataset_id", dtype=DataType.VARCHAR, max_length=128),
                    FieldSchema(name="prompt", dtype=DataType.VARCHAR, max_length=2048),
                    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embeddings.dim),
                ]
                schema = CollectionSchema(fields=fields, description="EvalGrid golden & edge-case prompts")
                col = Collection(name=self.collection_name, schema=schema, using=self._milvus_alias)
                col.create_index(
                    field_name="embedding",
                    index_params={"metric_type": "COSINE", "index_type": "HNSW", "params": {"M": 16, "efConstruction": 128}},
                )
            else:
                col = Collection(name=self.collection_name, using=self._milvus_alias)
            col.load()
            self._milvus_col = col
            self.backend = "milvus"
            log_event(
                "storage.milvus_connected",
                host=self.settings.milvus_host,
                port=self.settings.milvus_port,
                collection=self.collection_name,
            )
        except Exception as exc:
            log_event("storage.milvus_fallback", level="WARNING", error=str(exc))
            self._milvus_col = None
            self.backend = "local_cosine"

    def upsert(self, item_id: str, dataset_id: str, prompt: str) -> None:
        vec = self.embeddings.embed(prompt)
        with self._lock:
            self._local_records[item_id] = {
                "id": item_id,
                "dataset_id": dataset_id,
                "prompt": prompt[:2000],
                "embedding": vec,
            }
        if self._milvus_col is not None:
            try:
                self._milvus_col.upsert([[item_id], [dataset_id], [prompt[:2000]], [vec]])
            except Exception as exc:
                log_event("storage.milvus_upsert_failed", level="WARNING", error=str(exc))

    def flush(self) -> None:
        if self._milvus_col is not None:
            try:
                self._milvus_col.flush()
            except Exception:
                pass

    def search_similar(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        q_vec = self.embeddings.embed(query)
        if self._milvus_col is not None:
            try:
                results = self._milvus_col.search(
                    data=[q_vec],
                    anns_field="embedding",
                    param={"metric_type": "COSINE", "params": {"ef": 64}},
                    limit=top_k,
                    output_fields=["dataset_id", "prompt"],
                )
                hits: list[dict[str, Any]] = []
                for hit in results[0]:
                    hits.append(
                        {
                            "id": hit.id,
                            "score": round(float(hit.score), 4),
                            "dataset_id": hit.entity.get("dataset_id"),
                            "prompt": hit.entity.get("prompt"),
                        }
                    )
                return hits
            except Exception:
                pass

        with self._lock:
            if not self._local_records:
                return []
            q_arr = np.asarray(q_vec, dtype=np.float32)
            q_norm = float(np.linalg.norm(q_arr))
            if q_norm <= 1e-8:
                return []
            scored: list[dict[str, Any]] = []
            for rec in self._local_records.values():
                v_arr = np.asarray(rec["embedding"], dtype=np.float32)
                if v_arr.shape != q_arr.shape:
                    continue
                v_norm = float(np.linalg.norm(v_arr))
                sim = float(np.dot(q_arr, v_arr) / (q_norm * v_norm)) if v_norm > 1e-8 else 0.0
                scored.append(
                    {
                        "id": rec["id"],
                        "score": round(sim, 4),
                        "dataset_id": rec["dataset_id"],
                        "prompt": rec["prompt"],
                    }
                )
            scored.sort(key=lambda r: r["score"], reverse=True)
            return scored[:top_k]

    def is_duplicate(self, prompt: str, threshold: float = 0.94) -> bool:
        hits = self.search_similar(prompt, top_k=1)
        return bool(hits and hits[0]["score"] >= threshold)

    def status(self) -> dict[str, Any]:
        local_count = len(self._local_records)
        count = local_count
        if self._milvus_col is not None:
            try:
                count = max(local_count, int(self._milvus_col.num_entities))
            except Exception:
                pass
        return {
            "backend": self.backend,
            "collection": self.collection_name,
            "indexed_count": count,
        }
