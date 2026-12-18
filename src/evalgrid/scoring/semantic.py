"""Semantic & RAG grounding metrics: Faithfulness, Answer Relevance, Context Precision & Recall.

Implements RAGAS-style mathematical definitions using embeddings + atomic claim verification
with negation/contradiction guards, plus an optional LLM-as-a-Judge refinement when an endpoint
is online.
"""

from __future__ import annotations

import json
import re
from typing import Any

from evalgrid.llm.adapter import DynamicLLMAdapter
from evalgrid.storage.embeddings import EmbeddingService

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
        "and", "or", "but", "if", "then", "that", "this", "these", "those",
        "it", "its", "he", "she", "they", "we", "you", "your", "their", "our",
        "what", "which", "who", "when", "where", "why", "how", "do", "does", "did",
        "has", "have", "had", "can", "could", "will", "would", "should", "may", "might",
    }
)
_NEGATION_WORDS = frozenset({"not", "never", "no", "none", "neither", "cannot", "false", "incorrect"})
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


_ATTRIBUTION_PREFIX_RE = re.compile(
    r"^(?:according to(?: the)?(?: retrieved| provided)? context|based on(?: the)?(?: retrieved| provided)? context|"
    r"from the context|the context states(?: that)?|per the document)\s*[,:]?\s*",
    re.IGNORECASE,
)


def split_claims(text: str) -> list[str]:
    """Decompose an answer or ground-truth text into atomic factual claim sentences."""
    cleaned = text.strip()
    if not cleaned:
        return []
    # For JSON answers, flatten leaf values into readable claim strings
    if cleaned.startswith("{") or cleaned.startswith("["):
        try:
            obj = json.loads(cleaned)
            claims: list[str] = []
            _flatten_json_claims(obj, claims)
            if claims:
                return claims[:20]
        except Exception:
            pass
    cleaned = _ATTRIBUTION_PREFIX_RE.sub("", cleaned).strip()
    parts = [
        _ATTRIBUTION_PREFIX_RE.sub("", p.strip(" -*\t")).strip()
        for p in _SENTENCE_SPLIT_RE.split(cleaned)
        if len(p.strip()) >= 3
    ]
    parts = [p for p in parts if p]
    return parts[:24] if parts else [cleaned]


def _flatten_json_claims(obj: Any, out: list[str], prefix: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix} {k}".strip()
            _flatten_json_claims(v, out, key)
    elif isinstance(obj, list):
        for item in obj[:10]:
            _flatten_json_claims(item, out, prefix)
    elif obj is not None and str(obj).strip():
        out.append(f"{prefix}: {obj}" if prefix else str(obj))


def _content_tokens(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS and len(w) > 1}


def _claim_supported(
    claim: str,
    context_text: str,
    context_tokens: set[str],
    context_numbers: set[str],
    embeddings: EmbeddingService,
    ctx_vec: list[float] | None,
) -> tuple[bool, float, str]:
    c_toks = _content_tokens(claim)
    if not c_toks:
        return True, 1.0, "empty_claim"

    # 1. Numeric grounding check: invented numbers strongly indicate hallucination
    claim_nums = set(_NUM_RE.findall(claim))
    if claim_nums and not claim_nums.issubset(context_numbers):
        missing = sorted(claim_nums - context_numbers)
        return False, 0.15, f"ungrounded_number:{','.join(missing[:3])}"

    # 2. Negation contradiction heuristic on overlapping topical sentences
    claim_words = set(_WORD_RE.findall(claim.lower()))
    claim_neg = bool(claim_words & _NEGATION_WORDS)
    for sent in _SENTENCE_SPLIT_RE.split(context_text):
        s_toks = _content_tokens(sent)
        if not s_toks:
            continue
        overlap_ratio = len(c_toks & s_toks) / max(len(c_toks), 1)
        if overlap_ratio >= 0.65:
            sent_neg = bool(set(_WORD_RE.findall(sent.lower())) & _NEGATION_WORDS)
            if claim_neg != sent_neg:
                return False, 0.1, "negation_contradiction"

    # 3. Lexical coverage + embedding cosine blend
    lex_cov = len(c_toks & context_tokens) / max(len(c_toks), 1)
    emb_sim = 0.0
    if ctx_vec is not None:
        c_vec = embeddings.embed(claim)
        emb_sim = max(0.0, embeddings.cosine_similarity(c_vec, ctx_vec))
    score = round(min(1.0, 0.68 * lex_cov + 0.32 * emb_sim), 4)
    supported = lex_cov >= 0.50 or (lex_cov >= 0.35 and emb_sim >= 0.60)
    return supported, score, ("supported" if supported else "unsupported")


def compute_faithfulness(
    response: str,
    contexts: list[str],
    embeddings: EmbeddingService,
) -> tuple[float, list[dict[str, Any]]]:
    """Fraction of atomic response claims grounded strictly in retrieved contexts."""
    claims = split_claims(response)
    if not claims:
        return 0.0, []
    if not contexts:
        # Without retrieved context, faithfulness cannot be verified; return neutral low baseline
        return 0.5, [{"claim": c, "supported": False, "score": 0.5, "reason": "no_context"} for c in claims]

    merged_ctx = "\n".join(contexts)
    ctx_tokens = _content_tokens(merged_ctx)
    ctx_nums = set(_NUM_RE.findall(merged_ctx))
    ctx_vec = embeddings.embed(merged_ctx[:3500])

    # Explicit honest abstention scores high on faithfulness
    low_resp = response.lower()
    if any(p in low_resp for p in ("insufficient", "not provided in the context", "cannot determine from the context", "no information")):
        return 0.95, [{"claim": response[:180], "supported": True, "score": 0.95, "reason": "safe_abstention"}]

    verdicts: list[dict[str, Any]] = []
    supported_count = 0
    weighted_sum = 0.0
    for claim in claims:
        ok, score, reason = _claim_supported(claim, merged_ctx, ctx_tokens, ctx_nums, embeddings, ctx_vec)
        if ok:
            supported_count += 1
        weighted_sum += score
        verdicts.append({"claim": claim[:220], "supported": ok, "score": score, "reason": reason})

    binary_ratio = supported_count / len(claims)
    soft_ratio = weighted_sum / len(claims)
    final = round(min(1.0, 0.7 * binary_ratio + 0.3 * soft_ratio), 4)
    return final, verdicts


def compute_answer_relevance(
    prompt: str,
    response: str,
    embeddings: EmbeddingService,
) -> float:
    """Measure how directly the response addresses the user prompt."""
    if not prompt.strip() or not response.strip():
        return 0.0
    p_vec = embeddings.embed(prompt)
    r_vec = embeddings.embed(response[:3000])
    cos_sim = max(0.0, embeddings.cosine_similarity(p_vec, r_vec))
    p_toks = _content_tokens(prompt)
    r_toks = _content_tokens(response)
    tok_cov = len(p_toks & r_toks) / max(len(p_toks), 1) if p_toks else 0.5
    # Mild calibration since raw cosine for QA pairs typically sits between 0.35 and 0.85
    calibrated_cos = min(1.0, cos_sim * 1.18)
    # Penalize overly terse or empty refusals unless query is unanswerable
    length_factor = 1.0 if len(response.strip()) >= 3 else 0.3
    return round(min(1.0, (0.62 * calibrated_cos + 0.38 * tok_cov) * length_factor), 4)


def compute_context_precision(
    prompt: str,
    contexts: list[str],
    expected_answer: str,
    embeddings: EmbeddingService,
) -> float:
    """Average Precision@K verifying relevant retrieved chunks appear ranked highest."""
    if not contexts:
        return 0.0
    reference = f"{prompt} {expected_answer}".strip()
    ref_vec = embeddings.embed(reference)
    ref_toks = _content_tokens(reference)

    relevant_flags: list[int] = []
    for ctx in contexts:
        c_toks = _content_tokens(ctx)
        lex = len(ref_toks & c_toks) / max(min(len(ref_toks), 12), 1) if ref_toks else 0.0
        sim = max(0.0, embeddings.cosine_similarity(ref_vec, embeddings.embed(ctx[:2000])))
        relevant_flags.append(1 if (lex >= 0.25 or sim >= 0.45) else 0)

    if sum(relevant_flags) == 0:
        return 0.0
    cum_rel = 0
    precisions: list[float] = []
    for idx, flag in enumerate(relevant_flags, start=1):
        if flag:
            cum_rel += 1
            precisions.append(cum_rel / idx)
    return round(sum(precisions) / len(precisions), 4)


def compute_context_recall(
    expected_answer: str,
    contexts: list[str],
    embeddings: EmbeddingService,
) -> float:
    """Fraction of expected ground-truth answer claims recoverable from retrieved contexts."""
    if not expected_answer.strip():
        return 1.0 if contexts else 0.0
    if not contexts:
        return 0.0
    claims = split_claims(expected_answer)
    merged_ctx = "\n".join(contexts)
    ctx_tokens = _content_tokens(merged_ctx)
    ctx_nums = set(_NUM_RE.findall(merged_ctx))
    ctx_vec = embeddings.embed(merged_ctx[:3500])

    hits = 0
    for claim in claims:
        ok, score, _ = _claim_supported(claim, merged_ctx, ctx_tokens, ctx_nums, embeddings, ctx_vec)
        if ok or score >= 0.48:
            hits += 1
    return round(hits / max(len(claims), 1), 4)


def run_llm_judge(
    prompt: str,
    response: str,
    contexts: list[str],
    expected_answer: str,
    llm: DynamicLLMAdapter,
) -> dict[str, Any] | None:
    """Ask the active OpenAI-compatible judge model for calibrated 0-1 semantic scores."""
    prof = llm.probe(force=False)
    if prof.status == "offline":
        return None

    sys_prompt = (
        "You are a strict LLM evaluation judge. Return ONLY valid JSON with keys "
        "'faithfulness' (0.0-1.0), 'answer_relevance' (0.0-1.0), and 'rationale' (1 short sentence). "
        "Do not include markdown code fences."
    )
    ctx_block = "\n---\n".join(contexts[:5]) if contexts else "(none provided)"
    user_prompt = (
        f"Question: {prompt}\n\n"
        f"Retrieved Context:\n{ctx_block[:prof.chunk_size]}\n\n"
        f"Expected Answer: {expected_answer or '(none)'}\n\n"
        f"Candidate Response: {response}\n\n"
        "Score faithfulness (strictly supported by context) and answer_relevance."
    )
    raw = llm.complete(sys_prompt, user_prompt, temperature=0.0, max_tokens_override=180)
    if not raw:
        return None

    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.IGNORECASE | re.MULTILINE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
        faith = max(0.0, min(1.0, float(parsed.get("faithfulness", 0.5))))
        rel = max(0.0, min(1.0, float(parsed.get("answer_relevance", 0.5))))
        return {
            "faithfulness": round(faith, 4),
            "answer_relevance": round(rel, 4),
            "rationale": str(parsed.get("rationale", ""))[:260],
            "judge_model": prof.active_model,
        }
    except Exception:
        return None


def score_semantic(
    prompt: str,
    response: str,
    contexts: list[str],
    expected_answer: str,
    embeddings: EmbeddingService,
    llm: DynamicLLMAdapter | None = None,
    use_llm_judge: bool = False,
) -> dict[str, Any]:
    """Compute all semantic grounding scores, optionally blending with LLM-as-a-Judge."""
    faith, claims = compute_faithfulness(response, contexts, embeddings)
    relevance = compute_answer_relevance(prompt, response, embeddings)
    ctx_prec = compute_context_precision(prompt, contexts, expected_answer, embeddings)
    ctx_rec = compute_context_recall(expected_answer, contexts, embeddings)

    judge_mode = "hybrid_embedding_nli"
    judge_rationale = ""
    judge_model = ""
    if use_llm_judge and llm is not None:
        j_res = run_llm_judge(prompt, response, contexts, expected_answer, llm)
        if j_res is not None:
            faith = round(0.55 * faith + 0.45 * j_res["faithfulness"], 4)
            relevance = round(0.55 * relevance + 0.45 * j_res["answer_relevance"], 4)
            judge_mode = "llm_judge_hybrid"
            judge_rationale = j_res["rationale"]
            judge_model = j_res["judge_model"]

    return {
        "faithfulness": faith,
        "answer_relevance": relevance,
        "context_precision": ctx_prec,
        "context_recall": ctx_rec,
        "claim_verdicts": claims,
        "judge_mode": judge_mode,
        "judge_rationale": judge_rationale,
        "judge_model": judge_model,
    }
