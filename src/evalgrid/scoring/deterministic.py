"""Deterministic scoring metrics: exact match, token F1, JSON/Schema validity, latency & cost."""

from __future__ import annotations

import json
import re
import string
from typing import Any

from jsonschema import Draft202012Validator

from evalgrid.config import Settings
from evalgrid.llm.adapter import estimate_tokens

# Per-1K token USD estimates (input, output). Local self-hosted models default to near-zero infra amortization.
MODEL_PRICING_PER_1K: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.0025, 0.010),
    "gpt-4o-mini": (0.00015, 0.0006),
    "claude-3.5-sonnet": (0.003, 0.015),
    "claude-3-haiku": (0.00025, 0.00125),
    "gemini-2.5-flash": (0.00015, 0.0006),
    "gemma-4": (0.00018, 0.00045),
    "qwen2.5": (0.00012, 0.00032),
    "llama3": (0.00015, 0.00038),
    "llama-3": (0.00015, 0.00038),
    "mistral": (0.0002, 0.0006),
}

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def normalize_text(text: str) -> str:
    """Normalize text following SQuAD-style QA evaluation rules."""
    low = text.lower().strip()
    low = "".join(ch for ch in low if ch not in string.punctuation)
    low = _ARTICLES_RE.sub(" ", low)
    return " ".join(low.split())


def compute_exact_match(response: str, expected: str) -> float:
    if not expected.strip():
        return 1.0 if response.strip() else 0.0
    norm_r = normalize_text(response)
    norm_e = normalize_text(expected)
    if norm_r == norm_e:
        return 1.0
    # Partial credit if normalized expected answer appears verbatim inside full sentence response
    if norm_e and norm_e in norm_r:
        return 0.85
    return 0.0


def compute_token_f1(response: str, expected: str) -> float:
    if not expected.strip():
        return 1.0 if response.strip() else 0.0
    r_tokens = normalize_text(response).split()
    e_tokens = normalize_text(expected).split()
    if not r_tokens or not e_tokens:
        return 0.0
    common: dict[str, int] = {}
    for tok in r_tokens:
        common[tok] = common.get(tok, 0) + 1
    overlap = 0
    for tok in e_tokens:
        if common.get(tok, 0) > 0:
            overlap += 1
            common[tok] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(r_tokens)
    recall = overlap / len(e_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def compute_keyword_coverage(response: str, required_keywords: list[str]) -> float:
    if not required_keywords:
        return 1.0
    low = response.lower()
    hits = sum(1 for kw in required_keywords if kw.lower().strip() in low)
    return round(hits / len(required_keywords), 4)


def validate_json_and_schema(
    response: str,
    expected_schema: dict[str, Any] | None = None,
    expect_json: bool = False,
) -> tuple[float | None, float | None, str]:
    """Validate JSON syntax and optional Draft 2020-12 JSON Schema."""
    should_check = expect_json or expected_schema is not None
    if not should_check:
        return None, None, ""

    cleaned = _FENCE_RE.sub("", response.strip()).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return 0.0, (0.0 if expected_schema is not None else None), f"Invalid JSON: {exc.msg}"

    if expected_schema is None:
        return 1.0, None, "Valid JSON"

    validator = Draft202012Validator(expected_schema)
    errors = sorted(validator.iter_errors(parsed), key=lambda e: list(e.path))
    if errors:
        return 1.0, 0.0, f"Schema mismatch: {errors[0].message}"
    return 1.0, 1.0, "Valid JSON matching schema"


def estimate_cost_usd(
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    settings: Settings,
) -> float:
    low = model_name.lower()
    in_rate = settings.default_cost_input_per_1k
    out_rate = settings.default_cost_output_per_1k
    for key, (kr_in, kr_out) in MODEL_PRICING_PER_1K.items():
        if key in low:
            in_rate, out_rate = kr_in, kr_out
            break
    cost = (prompt_tokens / 1000.0) * in_rate + (completion_tokens / 1000.0) * out_rate
    return round(cost, 6)


def score_deterministic(
    prompt: str,
    response: str,
    expected_answer: str,
    expected_schema: dict[str, Any] | None,
    required_keywords: list[str],
    expect_json: bool,
    model_name: str,
    ttft_ms: float,
    total_latency_ms: float,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    settings: Settings,
) -> dict[str, Any]:
    """Compute all objective/deterministic metrics for one response."""
    exact_match = compute_exact_match(response, expected_answer)
    token_f1 = compute_token_f1(response, expected_answer)
    kw_cov = compute_keyword_coverage(response, required_keywords)
    json_valid, schema_valid, schema_msg = validate_json_and_schema(
        response, expected_schema=expected_schema, expect_json=expect_json
    )

    p_tok = prompt_tokens if (prompt_tokens is not None and prompt_tokens > 0) else estimate_tokens(prompt)
    c_tok = completion_tokens if (completion_tokens is not None and completion_tokens > 0) else estimate_tokens(response)
    cost = estimate_cost_usd(model_name, p_tok, c_tok, settings)
    tps = round(c_tok / max(total_latency_ms / 1000.0, 0.001), 2) if total_latency_ms > 0 else 0.0

    parts = [token_f1]
    if expected_answer.strip():
        parts.append(exact_match)
    if required_keywords:
        parts.append(kw_cov)
    if json_valid is not None:
        parts.append(json_valid)
    if schema_valid is not None:
        parts.append(schema_valid)
    det_score = round(sum(parts) / max(len(parts), 1), 4)

    return {
        "exact_match": round(exact_match, 4),
        "token_f1": round(token_f1, 4),
        "keyword_coverage": kw_cov,
        "json_valid": json_valid,
        "schema_valid": schema_valid,
        "schema_message": schema_msg,
        "deterministic_score": det_score,
        "ttft_ms": round(float(ttft_ms), 2),
        "total_latency_ms": round(float(total_latency_ms), 2),
        "prompt_tokens": int(p_tok),
        "completion_tokens": int(c_tok),
        "tokens_per_second": tps,
        "estimated_cost_usd": cost,
    }
