"""Synthetic golden test case generator from production logs and edge-case failures."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from evalgrid.llm.adapter import DynamicLLMAdapter
from evalgrid.logging_setup import log_event
from evalgrid.storage.database import DatabaseRepository
from evalgrid.storage.object_store import ObjectStore
from evalgrid.storage.vector_index import VectorIndex


def _extract_ground_truth_deterministic(prompt: str, contexts: list[str], fallback: str) -> str:
    """Create a grounded reference answer strictly from retrieved context when LLM is offline."""
    if fallback.strip():
        return fallback.strip()
    if not contexts:
        return "Insufficient context provided to answer reliably."
    merged = " ".join(contexts)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", merged) if len(s.strip()) > 10]
    if not sents:
        return merged[:200]
    p_words = set(re.findall(r"[a-z0-9]+", prompt.lower()))
    best = max(sents, key=lambda s: len(p_words & set(re.findall(r"[a-z0-9]+", s.lower()))))
    return best[:260]


def generate_synthetic_cases(
    db: DatabaseRepository,
    vector_index: VectorIndex,
    object_store: ObjectStore,
    llm: DynamicLLMAdapter,
    target_dataset_id: str = "ds-synthetic-edge-cases",
    max_cases: int = 5,
    score_threshold: float = 0.78,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Turn low-scoring or edge-case production logs into deduplicated golden dataset cases."""
    flagged = db.get_failed_or_edge_evals(threshold=score_threshold, limit=max_cases * 3)
    if not flagged:
        # Fallback to recent evals so live demos always produce meaningful output
        flagged = db.list_evals(limit=max_cases)

    existing_ds = db.get_dataset(target_dataset_id)
    if not existing_ds:
        db.upsert_dataset(
            dataset_id=target_dataset_id,
            name="Synthetic Production Edge-Case Suite",
            description="Auto-curated golden dataset generated from flagged live traffic and failure logs.",
            domain="synthetic_regression",
            version="v1",
            source="synthetic_generator",
            minio_key=f"datasets/{target_dataset_id}/v1.json",
            case_count=0,
        )

    created: list[dict[str, Any]] = []
    skipped_duplicates = 0
    prof = llm.probe(force=False)
    llm_ready = use_llm and prof.status != "offline"

    for ev in flagged:
        if len(created) >= max_cases:
            break
        prompt = ev["prompt"].strip()
        contexts = ev.get("contexts") or []
        if not prompt:
            continue
        if vector_index.is_duplicate(prompt, threshold=0.95):
            skipped_duplicates += 1
            continue

        expected = ev.get("expected_answer", "")
        gen_mode = "deterministic_extractor"
        if llm_ready:
            raw = llm.complete(
                system_prompt=(
                    "Generate a concise, strictly context-grounded reference answer and return JSON "
                    '{"expected_answer": "...", "tags": ["edge_case", "..."]}. No markdown fences.'
                ),
                user_prompt=(
                    f"Original Prompt: {prompt}\n"
                    f"Contexts: {json.dumps(contexts[:3])}\n"
                    f"Observed Model Response (score={ev['overall_score']}): {ev['response'][:300]}"
                ),
                temperature=0.0,
                max_tokens_override=200,
            )
            if raw:
                s = raw.find("{")
                e = raw.rfind("}")
                if s != -1 and e > s:
                    try:
                        parsed = json.loads(raw[s : e + 1])
                        cand = str(parsed.get("expected_answer", "")).strip()
                        if cand:
                            expected = cand
                            gen_mode = f"llm:{prof.active_model}"
                    except Exception:
                        pass

        if not expected:
            expected = _extract_ground_truth_deterministic(prompt, contexts, "")

        case_id = f"syn-{uuid.uuid4().hex[:8]}"
        saved = db.add_golden_case(
            dataset_id=target_dataset_id,
            case_id=case_id,
            prompt=prompt,
            contexts=contexts,
            expected_answer=expected,
            tags=["synthetic", "edge_case", gen_mode],
            source_type="synthetic_from_logs",
        )
        vector_index.upsert(case_id, target_dataset_id, prompt)
        created.append({**saved, "source_eval_id": ev["id"], "generator": gen_mode})

    all_cases = db.list_cases(target_dataset_id, limit=500)
    snap_key = f"datasets/{target_dataset_id}/latest.json"
    object_store.put_json(
        snap_key,
        {"dataset_id": target_dataset_id, "case_count": len(all_cases), "cases": all_cases},
    )

    log_event(
        "dataset.synthetic_generated",
        target_dataset_id=target_dataset_id,
        created_count=len(created),
        skipped_duplicates=skipped_duplicates,
        minio_key=snap_key,
    )
    return {
        "target_dataset_id": target_dataset_id,
        "created_count": len(created),
        "skipped_duplicates": skipped_duplicates,
        "total_dataset_cases": len(all_cases),
        "minio_snapshot_key": snap_key,
        "cases": created,
    }
