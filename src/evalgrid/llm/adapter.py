"""Dynamic LLM capability prober, fallback router, streaming TTFT meter, and logged auto-tuner.

Features:
- Probes primary OpenAI-compatible endpoint (e.g. llama.cpp / vLLM at 10.210.8.154:8080/v1).
- Automatically falls back to LLM_FALLBACK_BASE_URL (e.g. local Ollama) if primary is offline.
- Discovers real context window from /v1/models (top-level max_model_len/context_length/n_ctx,
  nested llama.cpp meta.n_ctx, or Ollama /api/show).
- Honors LLM_TOKEN_MODE ("unlimited" omits artificial max_tokens cap so full capabilities run,
  "auto" scales output cap to context window, "fixed" enforces LLM_MAX_TOKENS).
- Dynamically tunes chunk_size, chunk_overlap, and judge_batch_size for the active model.
- Streams SSE responses when benchmarking live models so TTFT (time to first token) and total
  generation latency are accurately measured alongside exact prompt/completion token counts.
- Logs every single adaptation as structured event "llm.adapted" and maintains auditable history.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

from evalgrid.config import Settings
from evalgrid.logging_setup import log_event
from evalgrid.telemetry import LLM_ADAPTATIONS


@dataclass
class AdaptationRecord:
    """Single audited dynamic tuning decision."""

    timestamp: str
    parameter: str
    previous_value: str
    new_value: str
    reason: str
    active_base_url: str = ""
    active_model: str = ""


@dataclass
class LLMGenerationResult:
    """Output and real performance telemetry from a live LLM completion."""

    text: str
    model_used: str
    base_url: str
    backend: str
    ttft_ms: float
    total_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    tokens_per_second: float
    streamed: bool = True
    error: str = ""


@dataclass
class ActiveLLMProfile:
    """Resolved runtime LLM settings after probing endpoints and capabilities."""

    status: str = "unprobed"  # "online" | "fallback" | "offline"
    active_base_url: str = ""
    active_model: str = ""
    detected_backend: str = "unknown"  # "vllm" | "llama.cpp" | "ollama" | "openai-compatible" | "none"
    context_window: int = 8192
    token_mode: str = "unlimited"
    effective_max_tokens: int | None = None  # None = unlimited / server default
    chunk_size: int = 1500
    chunk_overlap: int = 200
    judge_batch_size: int = 4
    primary_reachable: bool = False
    fallback_reachable: bool = False
    primary_models: list[str] = field(default_factory=list)
    fallback_models: list[str] = field(default_factory=list)
    last_probe_error: str = ""
    last_probed_at: str = ""
    adaptations: list[AdaptationRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["effective_max_tokens_label"] = (
            "unlimited" if self.effective_max_tokens is None else str(self.effective_max_tokens)
        )
        return payload


def estimate_tokens(text: str) -> int:
    """Lightweight token estimator when a backend omits usage counts."""
    if not text:
        return 0
    words = len(text.split())
    char_est = max(1, len(text) // 4)
    return max(words, char_est)


class DynamicLLMAdapter:
    """Auto-adapting OpenAI-compatible LLM client with streaming TTFT & change logging."""

    def __init__(self, settings: Settings, persist_hook: Any = None) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._persist_hook = persist_hook
        self.profile = ActiveLLMProfile(
            active_base_url=settings.llm_base_url.rstrip("/"),
            active_model=settings.llm_model,
            token_mode=settings.llm_token_mode.lower(),
            context_window=settings.llm_context_window or 8192,
            chunk_size=settings.chunk_size or 1500,
            chunk_overlap=settings.chunk_overlap or 200,
        )
        self._last_probe_ts = 0.0

    def _record_adaptation(
        self,
        parameter: str,
        previous_value: Any,
        new_value: Any,
        reason: str,
    ) -> None:
        prev_str = "unlimited" if previous_value is None else str(previous_value)
        new_str = "unlimited" if new_value is None else str(new_value)
        if prev_str == new_str:
            return
        rec = AdaptationRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            parameter=parameter,
            previous_value=prev_str,
            new_value=new_str,
            reason=reason,
            active_base_url=self.profile.active_base_url,
            active_model=self.profile.active_model,
        )
        self.profile.adaptations.insert(0, rec)
        self.profile.adaptations = self.profile.adaptations[:120]
        LLM_ADAPTATIONS.labels(parameter=parameter).inc()
        log_event(
            "llm.adapted",
            level="INFO",
            parameter=parameter,
            previous_value=prev_str,
            new_value=new_str,
            reason=reason,
            active_base_url=self.profile.active_base_url,
            active_model=self.profile.active_model,
        )
        if self._persist_hook is not None:
            try:
                self._persist_hook(asdict(rec))
            except Exception:
                pass

    def probe(self, force: bool = False, probe_timeout: float = 2.5) -> ActiveLLMProfile:
        """Probe primary and fallback LLM endpoints and dynamically tune settings."""
        with self._lock:
            now = time.monotonic()
            if not force and self._last_probe_ts > 0 and (now - self._last_probe_ts) < 30.0:
                return self.profile

            old_status = self.profile.status
            old_url = self.profile.active_base_url
            old_model = self.profile.active_model
            old_backend = self.profile.detected_backend
            old_ctx = self.profile.context_window
            old_max_tok = self.profile.effective_max_tokens
            old_chunk = self.profile.chunk_size
            old_overlap = self.profile.chunk_overlap
            old_batch = self.profile.judge_batch_size

            primary_url = self.settings.llm_base_url.rstrip("/")
            fallback_url = self.settings.llm_fallback_base_url.rstrip("/")
            api_key = self.settings.llm_api_key

            chosen_url = ""
            chosen_model = self.settings.llm_model
            backend = "none"
            detected_ctx = 0
            primary_ok = False
            fallback_ok = False
            primary_models: list[str] = []
            fallback_models: list[str] = []
            error_msg = ""

            # 1. Probe primary endpoint
            ok, models, ctx, detected_backend, err = _probe_endpoint(
                primary_url, self.settings.llm_model, api_key, probe_timeout
            )
            if ok:
                primary_ok = True
                primary_models = models
                chosen_url = primary_url
                backend = detected_backend
                detected_ctx = ctx
                chosen_model = _pick_model(self.settings.llm_model, models)
                self.profile.status = "online"
            else:
                error_msg = f"Primary ({primary_url}) unreachable: {err}"

            # 2. Always probe fallback list too (useful for A/B testing local models), use if primary offline
            if fallback_url:
                ok_fb, models_fb, ctx_fb, backend_fb, err_fb = _probe_endpoint(
                    fallback_url, self.settings.llm_fallback_model, "", probe_timeout
                )
                if ok_fb:
                    fallback_ok = True
                    fallback_models = models_fb
                    if not primary_ok:
                        chosen_url = fallback_url
                        backend = backend_fb
                        detected_ctx = ctx_fb
                        chosen_model = _pick_model(self.settings.llm_fallback_model, models_fb)
                        self.profile.status = "fallback"
                elif not primary_ok:
                    error_msg = f"{error_msg}; Fallback ({fallback_url}) unreachable: {err_fb}"

            self.profile.primary_reachable = primary_ok
            self.profile.fallback_reachable = fallback_ok
            self.profile.primary_models = primary_models
            self.profile.fallback_models = fallback_models
            self.profile.last_probe_error = error_msg
            self.profile.last_probed_at = datetime.now(timezone.utc).isoformat()
            self._last_probe_ts = now

            if not chosen_url:
                self.profile.status = "offline"
                self.profile.detected_backend = "none"
                self._record_adaptation(
                    "status",
                    old_status,
                    "offline",
                    f"No LLM endpoints reachable; hybrid deterministic/embedding scoring active ({error_msg})",
                )
                return self.profile

            # 3. Compute optimal context window, max_tokens, chunking, and judge batch size
            effective_ctx = (
                self.settings.llm_context_window
                or detected_ctx
                or _infer_context_window(chosen_model)
            )
            token_mode = self.settings.llm_token_mode.strip().lower()
            if token_mode == "unlimited":
                effective_max_tokens: int | None = None
                tok_reason = (
                    f"LLM_TOKEN_MODE=unlimited configured; omitting artificial max_tokens cap "
                    f"so {chosen_model} can leverage its full {effective_ctx}-token context window."
                )
            elif token_mode == "fixed" and self.settings.llm_max_tokens > 0:
                effective_max_tokens = min(
                    self.settings.llm_max_tokens, max(256, effective_ctx // 2)
                )
                tok_reason = (
                    f"LLM_TOKEN_MODE=fixed enforced cap of {effective_max_tokens} tokens "
                    f"within {effective_ctx} context."
                )
            else:
                if effective_ctx >= 32768:
                    effective_max_tokens = None
                    tok_reason = (
                        f"Auto mode detected large context ({effective_ctx}); removing output cap."
                    )
                elif effective_ctx >= 16384:
                    effective_max_tokens = 4096
                    tok_reason = (
                        f"Auto mode tuned max_tokens=4096 for {effective_ctx}-token context."
                    )
                else:
                    effective_max_tokens = 2048
                    tok_reason = (
                        f"Auto mode tuned max_tokens=2048 for {effective_ctx}-token context."
                    )

            if self.settings.chunk_size > 0:
                chunk_size = self.settings.chunk_size
            elif effective_ctx >= 131072:
                chunk_size = 3200
            elif effective_ctx >= 32768:
                chunk_size = 2200
            elif effective_ctx >= 16384:
                chunk_size = 1500
            else:
                chunk_size = 900

            if self.settings.chunk_overlap > 0:
                chunk_overlap = self.settings.chunk_overlap
            else:
                chunk_overlap = max(120, int(chunk_size * 0.14))

            if effective_ctx >= 65536:
                judge_batch_size = 8
            elif effective_ctx >= 16384:
                judge_batch_size = 4
            else:
                judge_batch_size = 2

            # 4. Update profile and log every parameter change
            self.profile.active_base_url = chosen_url
            self.profile.active_model = chosen_model
            self.profile.detected_backend = backend
            self.profile.context_window = effective_ctx
            self.profile.token_mode = token_mode
            self.profile.effective_max_tokens = effective_max_tokens
            self.profile.chunk_size = chunk_size
            self.profile.chunk_overlap = chunk_overlap
            self.profile.judge_batch_size = judge_batch_size

            if self.profile.status != old_status:
                self._record_adaptation(
                    "status",
                    old_status,
                    self.profile.status,
                    f"Endpoint probe transitioned LLM status to {self.profile.status} ({chosen_url})",
                )
            if chosen_url != old_url:
                reason = (
                    f"Switched to fallback {backend} endpoint because primary was offline ({error_msg})"
                    if not primary_ok and fallback_ok
                    else f"Connected to primary {backend} endpoint"
                )
                self._record_adaptation("active_base_url", old_url, chosen_url, reason)
            if chosen_model != old_model:
                self._record_adaptation(
                    "active_model",
                    old_model,
                    chosen_model,
                    f"Selected best matching model reported by {chosen_url}",
                )
            if backend != old_backend:
                self._record_adaptation(
                    "detected_backend",
                    old_backend,
                    backend,
                    f"Auto-identified inference backend protocol at {chosen_url}",
                )
            if effective_ctx != old_ctx:
                self._record_adaptation(
                    "context_window",
                    old_ctx,
                    effective_ctx,
                    f"Detected/inferred context length for {chosen_model} on {backend}",
                )
            if effective_max_tokens != old_max_tok:
                self._record_adaptation(
                    "effective_max_tokens",
                    old_max_tok,
                    effective_max_tokens,
                    tok_reason,
                )
            if chunk_size != old_chunk:
                self._record_adaptation(
                    "chunk_size",
                    old_chunk,
                    chunk_size,
                    f"Adaptive chunking sized for {effective_ctx}-token context window",
                )
            if chunk_overlap != old_overlap:
                self._record_adaptation(
                    "chunk_overlap",
                    old_overlap,
                    chunk_overlap,
                    "Scaled overlap to ~14% of chunk_size to preserve claim boundaries",
                )
            if judge_batch_size != old_batch:
                self._record_adaptation(
                    "judge_batch_size",
                    old_batch,
                    judge_batch_size,
                    f"Adjusted evaluation judge batch size for {effective_ctx}-token window",
                )

            return self.profile

    def list_all_models(self) -> list[dict[str, Any]]:
        """List reachable candidate models across primary and fallback servers."""
        prof = self.probe(force=False)
        items: list[dict[str, Any]] = []
        if prof.primary_reachable:
            for m in prof.primary_models:
                if "embed" in m.lower():
                    continue
                items.append(
                    {
                        "model": m,
                        "base_url": self.settings.llm_base_url.rstrip("/"),
                        "tier": "primary",
                        "active": m == prof.active_model
                        and self.settings.llm_base_url.rstrip("/") == prof.active_base_url,
                    }
                )
        if prof.fallback_reachable:
            for m in prof.fallback_models:
                if "embed" in m.lower():
                    continue
                items.append(
                    {
                        "model": m,
                        "base_url": self.settings.llm_fallback_base_url.rstrip("/"),
                        "tier": "fallback",
                        "active": m == prof.active_model
                        and self.settings.llm_fallback_base_url.rstrip("/") == prof.active_base_url,
                    }
                )
        return items

    def override_config(
        self,
        base_url: str | None = None,
        model: str | None = None,
        token_mode: str | None = None,
        max_tokens: int | None = None,
        context_window: int | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> ActiveLLMProfile:
        """Dynamically reconfigure endpoint/model/mode at runtime and re-probe."""
        if base_url is not None and base_url.strip():
            self.settings.llm_base_url = base_url.strip()
        if model is not None and model.strip():
            self.settings.llm_model = model.strip()
        if token_mode is not None and token_mode.strip():
            new_tm = token_mode.strip().lower()
            prev_tm = self.profile.token_mode
            self.settings.llm_token_mode = new_tm
            self.profile.token_mode = new_tm
            if new_tm != prev_tm:
                self._record_adaptation(
                    "token_mode",
                    prev_tm,
                    new_tm,
                    f"Runtime override changed LLM token mode to '{new_tm}'.",
                )
        if max_tokens is not None:
            self.settings.llm_max_tokens = max(0, int(max_tokens))
        if context_window is not None:
            self.settings.llm_context_window = max(0, int(context_window))
        if chunk_size is not None:
            self.settings.chunk_size = max(0, int(chunk_size))
        if chunk_overlap is not None:
            self.settings.chunk_overlap = max(0, int(chunk_overlap))
        return self.probe(force=True)

    def _resolve_target(
        self,
        model_override: str | None = None,
        base_url_override: str | None = None,
    ) -> tuple[str, str, str, str]:
        """Resolve (base_url, model, backend, api_key) for a completion call."""
        prof = self.probe(force=False)
        if base_url_override:
            url = base_url_override.rstrip("/")
            key = (
                self.settings.llm_api_key
                if url == self.settings.llm_base_url.rstrip("/")
                else ""
            )
            return url, (model_override or prof.active_model), "override", key

        if model_override:
            if prof.primary_reachable and any(
                model_override.lower() in m.lower() for m in prof.primary_models
            ):
                return (
                    self.settings.llm_base_url.rstrip("/"),
                    _pick_model(model_override, prof.primary_models),
                    "primary",
                    self.settings.llm_api_key,
                )
            if prof.fallback_reachable and any(
                model_override.lower() in m.lower() for m in prof.fallback_models
            ):
                return (
                    self.settings.llm_fallback_base_url.rstrip("/"),
                    _pick_model(model_override, prof.fallback_models),
                    "ollama",
                    "",
                )

        if prof.status == "offline" or not prof.active_base_url:
            return "", model_override or prof.active_model, "none", ""
        key = self.settings.llm_api_key if prof.primary_reachable else ""
        return prof.active_base_url, model_override or prof.active_model, prof.detected_backend, key

    def generate_with_metrics(
        self,
        system_prompt: str,
        user_prompt: str,
        model_override: str | None = None,
        base_url_override: str | None = None,
        temperature: float | None = None,
        max_tokens_override: int | None = None,
        stream: bool = True,
    ) -> LLMGenerationResult:
        """Run a chat completion and measure real streaming TTFT, total latency, and tokens."""
        base_url, model, backend, api_key = self._resolve_target(model_override, base_url_override)
        if not base_url:
            return LLMGenerationResult(
                text="",
                model_used=model,
                base_url="",
                backend="none",
                ttft_ms=0.0,
                total_latency_ms=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                tokens_per_second=0.0,
                streamed=False,
                error="No reachable LLM endpoint.",
            )

        url = f"{base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.settings.llm_temperature if temperature is None else temperature,
            "stream": stream,
        }
        effort = (self.settings.llm_reasoning_effort or "").strip()
        if effort:
            body["reasoning_effort"] = effort
        # Only set max_tokens if explicitly requested or non-unlimited mode
        eff_max = (
            max_tokens_override
            if max_tokens_override is not None
            else self.profile.effective_max_tokens
        )
        if eff_max is not None and eff_max > 0:
            body["max_tokens"] = eff_max

        prompt_text = f"{system_prompt}\n{user_prompt}"
        start = time.perf_counter()
        first_token_at: float | None = None
        chunks: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0

        try:
            with httpx.Client(timeout=self.settings.llm_timeout) as client:
                if stream:
                    with client.stream("POST", url, headers=headers, json=body) as resp:
                        resp.raise_for_status()
                        for line in resp.iter_lines():
                            if not line:
                                continue
                            if not line.startswith("data:"):
                                continue
                            payload_str = line[5:].strip()
                            if payload_str == "[DONE]":
                                break
                            try:
                                event = json.loads(payload_str)
                            except json.JSONDecodeError:
                                continue
                            usage = event.get("usage")
                            if isinstance(usage, dict):
                                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                                completion_tokens = int(
                                    usage.get("completion_tokens") or completion_tokens
                                )
                            choices = event.get("choices") or []
                            if choices:
                                delta = choices[0].get("delta") or {}
                                token = delta.get("content") or ""
                                if token:
                                    if first_token_at is None:
                                        first_token_at = time.perf_counter()
                                    chunks.append(token)
                else:
                    resp = client.post(url, headers=headers, json=body)
                    resp.raise_for_status()
                    data = resp.json()
                    first_token_at = time.perf_counter()
                    choices = data.get("choices") or []
                    if choices:
                        chunks.append(str((choices[0].get("message") or {}).get("content", "")))
                    usage = data.get("usage") or {}
                    prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    completion_tokens = int(usage.get("completion_tokens") or 0)

            end = time.perf_counter()
            full_text = "".join(chunks).strip()
            total_ms = round((end - start) * 1000.0, 2)
            ttft_ms = round(((first_token_at or end) - start) * 1000.0, 2)
            if prompt_tokens <= 0:
                prompt_tokens = estimate_tokens(prompt_text)
            if completion_tokens <= 0:
                completion_tokens = estimate_tokens(full_text)
            tps = round(completion_tokens / max(total_ms / 1000.0, 0.001), 2)

            return LLMGenerationResult(
                text=full_text,
                model_used=model,
                base_url=base_url,
                backend=backend,
                ttft_ms=ttft_ms,
                total_latency_ms=total_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                tokens_per_second=tps,
                streamed=stream,
            )
        except Exception as exc:
            end = time.perf_counter()
            log_event(
                "llm.completion_failed",
                level="WARNING",
                endpoint=url,
                model=model,
                error=str(exc),
            )
            return LLMGenerationResult(
                text="",
                model_used=model,
                base_url=base_url,
                backend=backend,
                ttft_ms=0.0,
                total_latency_ms=round((end - start) * 1000.0, 2),
                prompt_tokens=estimate_tokens(prompt_text),
                completion_tokens=0,
                tokens_per_second=0.0,
                streamed=stream,
                error=str(exc),
            )

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens_override: int | None = None,
    ) -> str | None:
        """Convenience wrapper returning completion text or None when offline."""
        res = self.generate_with_metrics(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens_override=max_tokens_override,
            stream=False,
        )
        if res.error or not res.text:
            return None
        return res.text


def _probe_endpoint(
    base_url: str,
    preferred_model: str,
    api_key: str,
    timeout: float,
) -> tuple[bool, list[str], int, str, str]:
    if not base_url:
        return False, [], 0, "none", "empty URL"
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    root_url = base_url[:-3] if base_url.endswith("/v1") else base_url
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(f"{base_url}/models", headers=headers)
            resp.raise_for_status()
            payload = resp.json()
            models: list[str] = []
            max_model_len = 0
            entries = payload.get("data") or payload.get("models") or []
            for item in entries:
                mid = str(item.get("id") or item.get("name") or "").strip()
                if mid:
                    models.append(mid)
                for key in ("max_model_len", "context_length", "n_ctx"):
                    val = item.get(key)
                    if isinstance(val, int) and val > max_model_len:
                        max_model_len = val
                meta = item.get("meta")
                if isinstance(meta, dict):
                    for key in ("n_ctx", "n_ctx_train", "context_length"):
                        val = meta.get(key)
                        if isinstance(val, int) and val > max_model_len:
                            max_model_len = val

            backend = _detect_backend(root_url, client, payload)
            selected = _pick_model(preferred_model, models)
            if backend == "ollama" and selected and max_model_len == 0:
                max_model_len = _query_ollama_context(root_url, selected, client)

            return True, models, max_model_len, backend, ""
    except Exception as exc:
        return False, [], 0, "none", str(exc)


def _detect_backend(root_url: str, client: httpx.Client, models_payload: dict[str, Any]) -> str:
    raw = str(models_payload).lower()
    if "vllm" in raw:
        return "vllm"
    if "llamacpp" in raw or "llama.cpp" in raw or "gguf" in raw:
        return "llama.cpp"
    try:
        r = client.get(f"{root_url}/api/tags")
        if r.status_code == 200 and "models" in r.json():
            return "ollama"
    except Exception:
        pass
    return "openai-compatible"


def _query_ollama_context(root_url: str, model: str, client: httpx.Client) -> int:
    try:
        r = client.post(f"{root_url}/api/show", json={"name": model})
        if r.status_code == 200:
            info = r.json().get("model_info") or {}
            for k, v in info.items():
                if k.endswith(".context_length") and isinstance(v, int) and v > 0:
                    return v
    except Exception:
        pass
    return 0


def _pick_model(preferred: str, available: list[str]) -> str:
    if not available:
        return preferred
    if preferred in available:
        return preferred
    pref_low = preferred.lower()
    for m in available:
        if pref_low and pref_low in m.lower():
            return m
    chat_models = [m for m in available if "embed" not in m.lower()]
    return chat_models[0] if chat_models else available[0]


def _infer_context_window(model: str) -> int:
    low = model.lower()
    if any(k in low for k in ("gemma-4", "gemma4")):
        return 131072
    if any(k in low for k in ("qwen2.5", "llama-3.1", "llama3.1")):
        return 32768
    if any(k in low for k in ("mistral", "mixtral", "deepseek")):
        return 16384
    return 8192
