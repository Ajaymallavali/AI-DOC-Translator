"""Unified LLM client supporting Gemini, local Ollama, OpenAI-compatible, and Anthropic APIs."""
from __future__ import annotations

import base64
import json
import logging
import random
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)

_GEMINI_COOLDOWN_LOCK = threading.Lock()
_GEMINI_MODEL_COOLDOWNS: dict[str, float] = {}
_OLLAMA_PROBE_LOCK = threading.Lock()
_OLLAMA_PROBE_CACHE: dict[str, Any] = {"url": None, "available": False, "expires_at": 0.0}

GEMINI_TEXT_CANDIDATES: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
)


def reset_provider_cooldowns() -> None:
    """Clear cached model cooldowns and Ollama reachability probes (helpful for tests)."""
    with _GEMINI_COOLDOWN_LOCK:
        _GEMINI_MODEL_COOLDOWNS.clear()
    with _OLLAMA_PROBE_LOCK:
        _OLLAMA_PROBE_CACHE.update({"url": None, "available": False, "expires_at": 0.0})


def _probe_ollama_endpoint(base_url: str, timeout: float = 1.5) -> bool:
    tags_url = base_url.rstrip("/")
    if tags_url.endswith("/v1"):
        tags_url = tags_url[:-3]
    tags_url = f"{tags_url}/api/tags"
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(tags_url)
            return resp.status_code == 200 and "models" in resp.text
    except Exception:
        return False


def resolve_ollama_base_url(force_refresh: bool = False) -> tuple[str, bool]:
    """Return (ollama_v1_url, is_reachable), falling back from Docker host to 127.0.0.1 cleanly."""
    configured = (settings.OLLAMA_BASE_URL or "http://127.0.0.1:11434/v1").strip()
    now = time.monotonic()
    with _OLLAMA_PROBE_LOCK:
        if not force_refresh and now < float(_OLLAMA_PROBE_CACHE.get("expires_at") or 0.0):
            return str(_OLLAMA_PROBE_CACHE["url"] or configured), bool(_OLLAMA_PROBE_CACHE["available"])

    candidates = [configured]
    if "host.docker.internal" in configured:
        candidates.append(configured.replace("host.docker.internal", "127.0.0.1"))
    elif "127.0.0.1" not in configured and "localhost" not in configured:
        candidates.append("http://127.0.0.1:11434/v1")

    chosen_url = configured
    reachable = False
    for cand in candidates:
        if _probe_ollama_endpoint(cand):
            chosen_url = cand
            reachable = True
            break

    with _OLLAMA_PROBE_LOCK:
        _OLLAMA_PROBE_CACHE["url"] = chosen_url
        _OLLAMA_PROBE_CACHE["available"] = reachable
        _OLLAMA_PROBE_CACHE["expires_at"] = time.monotonic() + (60.0 if reachable else 20.0)
    return chosen_url, reachable


@dataclass
class LLMUsage:
    provider: str = "none"
    model: str = "none"
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
        }


class AdaptiveConcurrencyController:
    """
    Thread-safe AIMD concurrency controller that scales parallel translation
    worker permits smoothly based on upstream latency and HTTP 429/503 signals.
    """

    def __init__(
        self,
        initial_workers: int = 6,
        min_workers: int = 2,
        max_workers: int = 12,
    ) -> None:
        self.min_workers = max(1, min_workers)
        self.max_workers = max(self.min_workers, max_workers)
        self._limit = max(self.min_workers, min(self.max_workers, initial_workers))
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._in_flight = 0
        self._healthy_streak = 0
        self._latencies_ms: deque[float] = deque(maxlen=40)
        self.rate_limit_hits = 0
        self.error_hits = 0
        self.scale_ups = 0
        self.scale_downs = 0
        self._cooldown_until = 0.0

    @property
    def current_limit(self) -> int:
        with self._lock:
            return self._limit

    def acquire(self, cancel_cb: Any | None = None) -> None:
        while True:
            if cancel_cb:
                cancel_cb()
            with self._lock:
                now = time.monotonic()
                wait_cool = self._cooldown_until - now
                if wait_cool <= 0.0 and self._in_flight < self._limit:
                    self._in_flight += 1
                    return
                timeout = max(0.05, min(0.5, wait_cool if wait_cool > 0 else 0.25))
                self._cond.wait(timeout=timeout)

    def release(self, latency_s: float, status_code: int = 200) -> None:
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)
            self._latencies_ms.append(round(max(0.0, latency_s) * 1000.0, 1))
            if status_code in {429, 503, 529} or status_code >= 500:
                self.error_hits += 1
                if status_code == 429:
                    self.rate_limit_hits += 1
                self._healthy_streak = 0
                new_lim = max(self.min_workers, int(self._limit * 0.6))
                if new_lim < self._limit:
                    self._limit = new_lim
                    self.scale_downs += 1
                self._cooldown_until = max(self._cooldown_until, time.monotonic() + (0.9 if status_code == 429 else 0.4))
            else:
                self._healthy_streak += 1
                if latency_s < 4.5 and self._healthy_streak >= max(3, self._limit):
                    self._healthy_streak = 0
                    if self._limit < self.max_workers:
                        self._limit += 1
                        self.scale_ups += 1
            self._cond.notify_all()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_ms = round(sum(self._latencies_ms) / len(self._latencies_ms), 1) if self._latencies_ms else 0.0
            return {
                "current_limit": self._limit,
                "in_flight": self._in_flight,
                "min_workers": self.min_workers,
                "max_workers": self.max_workers,
                "avg_latency_ms": avg_ms,
                "rate_limit_hits": self.rate_limit_hits,
                "error_hits": self.error_hits,
                "scale_ups": self.scale_ups,
                "scale_downs": self.scale_downs,
            }


class LLMClient:
    """Provider-agnostic LLM client (Gemini / Ollama / OpenAI / Anthropic)."""

    def __init__(self) -> None:
        self.provider = settings.active_llm_provider()
        if self.provider == "gemini":
            self.model = settings.GEMINI_MODEL
        elif self.provider == "ollama":
            self.model = settings.OLLAMA_MODEL
        elif self.provider == "openai":
            self.model = settings.OPENAI_MODEL
        elif self.provider == "anthropic":
            self.model = settings.ANTHROPIC_MODEL
        else:
            self.model = "none"
        self.usage = LLMUsage(provider=self.provider or "none", model=self.model)
        self._usage_lock = threading.Lock()
        self.fallback_events: list[dict[str, Any]] = []
        self.concurrency = AdaptiveConcurrencyController(
            initial_workers=max(2, int(getattr(settings, "LLM_CONCURRENCY", 6) or 6)),
            min_workers=2,
            max_workers=12,
        )

    def record_fallback(
        self,
        original_provider: str,
        fallback_provider: str,
        reason: str,
        affected_batch: int | str | None = None,
    ) -> None:
        with self._usage_lock:
            if len(self.fallback_events) < 200:
                self.fallback_events.append(
                    {
                        "original_provider": original_provider,
                        "fallback_provider": fallback_provider,
                        "reason": str(reason)[:220],
                        "affected_batch": affected_batch,
                    }
                )

    def _record_usage(self, calls: int = 1, input_tokens: int = 0, output_tokens: int = 0) -> None:
        with self._usage_lock:
            self.usage.calls += calls
            self.usage.input_tokens += input_tokens
            self.usage.output_tokens += output_tokens

    @property
    def is_configured(self) -> bool:
        return self.provider is not None

    @property
    def has_local_qwen(self) -> bool:
        """Return True when local Ollama (e.g. qwen2.5:3b) is enabled and reachable."""
        if not settings.OLLAMA_ENABLED:
            return False
        _, reachable = resolve_ollama_base_url()
        return reachable

    @property
    def gemini_ready(self) -> bool:
        """Return True if Gemini has at least one non-cooled model candidate."""
        if self.provider != "gemini":
            return False
        now = time.monotonic()
        with _GEMINI_COOLDOWN_LOCK:
            return any(now >= _GEMINI_MODEL_COOLDOWNS.get(m, 0.0) for m in GEMINI_TEXT_CANDIDATES)

    def complete_json_via_qwen(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = 2048,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        """Run JSON completion directly against local Ollama/Qwen for dual-engine workload splitting or failover."""
        ollama_url, reachable = resolve_ollama_base_url()
        if not settings.OLLAMA_ENABLED or not reachable:
            raise RuntimeError("Local Ollama Qwen engine is unavailable.")
        raw_text = self._call_openai_compatible(
            base_url=ollama_url,
            api_key="ollama",
            model=settings.OLLAMA_MODEL,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=settings.LLM_TIMEOUT_SECONDS,
            json_mode=True,
        )
        return extract_json_object(raw_text)

    @property
    def supports_vision(self) -> bool:
        """Return True if the active LLM provider/model accepts image inputs for scanned OCR."""
        if not self.provider:
            return False
        if self.provider in {"gemini", "openai", "anthropic"}:
            return True
        if self.provider == "ollama":
            m = (self.model or "").lower()
            return any(tag in m for tag in ("vl", "vision", "llava", "minicpm", "gemma3", "bakllava", "moondream"))
        return False

    def complete_json_with_image(
        self,
        system_prompt: str,
        user_prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        max_tokens: int | None = 2048,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        """Call a vision-capable LLM with an image page + prompt and parse strict JSON."""
        if not self.supports_vision:
            raise RuntimeError(f"Active LLM '{self.provider}:{self.model}' does not support vision inputs.")
        if self.usage.calls >= settings.MAX_LLM_CALLS_PER_JOB:
            raise RuntimeError(
                f"LLM call budget exceeded ({settings.MAX_LLM_CALLS_PER_JOB} calls max per job)."
            )

        b64 = base64.b64encode(image_bytes).decode("ascii")
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                if self.provider == "gemini":
                    payload: dict[str, Any] = {
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{
                            "role": "user",
                            "parts": [
                                {"inlineData": {"mimeType": mime_type, "data": b64}},
                                {"text": user_prompt},
                            ],
                        }],
                        "generationConfig": {
                            "temperature": temperature,
                            "responseMimeType": "application/json",
                        },
                    }
                    if max_tokens:
                        payload["generationConfig"]["maxOutputTokens"] = max_tokens
                    data = self._gemini_post_with_model_fallback(payload)
                    parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
                    raw_text = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
                    return extract_json_object(raw_text)

                if self.provider == "anthropic":
                    headers = {
                        "x-api-key": settings.ANTHROPIC_API_KEY.strip(),
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    }
                    payload = {
                        "model": settings.ANTHROPIC_MODEL.strip(),
                        "max_tokens": max_tokens or 2048,
                        "temperature": temperature,
                        "system": system_prompt,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "image", "source": {"type": "base64", "media_type": mime_type, "data": b64}},
                                {"type": "text", "text": user_prompt},
                            ],
                        }],
                    }
                    with httpx.Client(timeout=settings.ANTHROPIC_TIMEOUT_SECONDS) as client:
                        resp = client.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload)
                    if resp.status_code in {429, 500, 502, 503, 529}:
                        raise RuntimeError(f"Anthropic vision transient error {resp.status_code}: {resp.text[:300]}")
                    if resp.status_code >= 400:
                        raise ValueError(f"Anthropic vision API error {resp.status_code}: {resp.text[:400]}")
                    data = data_json = resp.json()
                    usage = data_json.get("usage", {})
                    self._record_usage(
                        calls=1,
                        input_tokens=int(usage.get("input_tokens", 0) or 0),
                        output_tokens=int(usage.get("output_tokens", 0) or 0),
                    )
                    parts = [b.get("text", "") for b in data.get("content", []) if isinstance(b, dict) and b.get("type") == "text"]
                    return extract_json_object("\n".join(parts).strip())

                # OpenAI / Ollama vision chat completions
                base_url = resolve_ollama_base_url()[0] if self.provider == "ollama" else settings.OPENAI_BASE_URL
                api_key = "ollama" if self.provider == "ollama" else settings.OPENAI_API_KEY.strip()
                model = settings.OLLAMA_MODEL if self.provider == "ollama" else settings.OPENAI_MODEL.strip()
                url = f"{base_url.rstrip('/')}/chat/completions"
                headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                payload = {
                    "model": model,
                    "temperature": temperature,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                                {"type": "text", "text": user_prompt},
                            ],
                        },
                    ],
                }
                if max_tokens:
                    payload["max_tokens"] = max_tokens
                with httpx.Client(timeout=settings.LLM_TIMEOUT_SECONDS) as client:
                    resp = client.post(url, headers=headers, json=payload)
                if resp.status_code in {429, 500, 502, 503}:
                    raise RuntimeError(f"Vision transient error {resp.status_code}: {resp.text[:300]}")
                if resp.status_code >= 400:
                    raise ValueError(f"Vision API error {resp.status_code}: {resp.text[:400]}")
                data = resp.json()
                self.usage.calls += 1
                raw_text = ((data.get("choices") or [{}])[0].get("message", {}).get("content", "") or "").strip()
                return extract_json_object(raw_text)
            except (httpx.TimeoutException, httpx.TransportError, RuntimeError) as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Vision OCR request failed: {last_err}")

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        raw_text = self.complete_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            json_mode=True,
        )
        return extract_json_object(raw_text)

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        if not self.is_configured:
            raise RuntimeError("No LLM provider is configured.")

        with self._usage_lock:
            if self.usage.calls >= settings.MAX_LLM_CALLS_PER_JOB:
                raise RuntimeError(
                    f"LLM call budget exceeded ({settings.MAX_LLM_CALLS_PER_JOB} calls max per job)."
                )

        last_err: Exception | None = None
        for attempt in range(2 if self.provider == "gemini" else 3):
            try:
                if self.provider == "gemini":
                    return self._call_gemini(
                        system_prompt,
                        user_prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        json_mode=json_mode,
                    )
                if self.provider == "ollama":
                    ollama_url, _ = resolve_ollama_base_url()
                    return self._call_openai_compatible(
                        base_url=ollama_url,
                        api_key="ollama",
                        model=settings.OLLAMA_MODEL,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        timeout=settings.LLM_TIMEOUT_SECONDS,
                        json_mode=json_mode,
                    )
                if self.provider == "anthropic":
                    return self._call_anthropic(
                        system_prompt, user_prompt, max_tokens=max_tokens, temperature=temperature
                    )
                return self._call_openai_compatible(
                    base_url=settings.OPENAI_BASE_URL,
                    api_key=settings.OPENAI_API_KEY.strip(),
                    model=settings.OPENAI_MODEL.strip(),
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=settings.LLM_TIMEOUT_SECONDS,
                    json_mode=json_mode,
                )
            except (httpx.TimeoutException, httpx.TransportError, RuntimeError) as exc:
                last_err = exc
                if self.provider == "gemini" and "429" in str(exc) and not self.gemini_ready:
                    # All Gemini models are in rate-limit cooldown; fail fast so Qwen/fallback takes over immediately
                    raise
                max_attempts = 2 if self.provider == "gemini" else 3
                if attempt + 1 < max_attempts:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"LLM request failed: {last_err}")

    def _gemini_post_with_model_fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Post to Gemini generateContent with multi-model cooldown tracking and 429/503/404 rotation."""
        api_key = settings.GEMINI_API_KEY.strip()
        primary = (self.model if self.provider == "gemini" and self.model != "none" else settings.GEMINI_MODEL).strip()
        raw_candidates = [primary]
        for alt in GEMINI_TEXT_CANDIDATES:
            if alt not in raw_candidates:
                raw_candidates.append(alt)

        now = time.monotonic()
        with _GEMINI_COOLDOWN_LOCK:
            ready = [m for m in raw_candidates if now >= _GEMINI_MODEL_COOLDOWNS.get(m, 0.0)]
            cooled = sorted(
                [m for m in raw_candidates if m not in ready],
                key=lambda m: _GEMINI_MODEL_COOLDOWNS.get(m, 0.0),
            )
            candidates = ready if ready else cooled[:2]

        resp = None
        last_status = 503
        last_text = ""
        for idx, model_name in enumerate(candidates):
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
                f"?key={api_key}"
            )
            with httpx.Client(timeout=settings.GEMINI_TIMEOUT_SECONDS) as client:
                resp = client.post(url, json=payload)
            last_status = resp.status_code
            last_text = resp.text[:300]

            if resp.status_code == 404:
                with _GEMINI_COOLDOWN_LOCK:
                    _GEMINI_MODEL_COOLDOWNS[model_name] = time.monotonic() + 3600.0
                if idx + 1 < len(candidates):
                    logger.warning("Gemini model '%s' returned 404; trying fallback model.", model_name)
                    continue
                break

            if resp.status_code in {429, 500, 502, 503}:
                cool_secs = 15.0 if resp.status_code == 429 else 10.0
                with _GEMINI_COOLDOWN_LOCK:
                    _GEMINI_MODEL_COOLDOWNS[model_name] = time.monotonic() + cool_secs
                if idx + 1 < len(candidates):
                    next_model = candidates[idx + 1]
                    self.record_fallback(
                        original_provider=f"gemini/{model_name}",
                        fallback_provider=f"gemini/{next_model}",
                        reason=f"HTTP {resp.status_code}",
                    )
                    if resp.status_code == 429:
                        time.sleep(min(1.5, 0.35 + random.uniform(0.05, 0.35)))
                    logger.warning(
                        "Gemini model '%s' returned %s; rotating to fallback model.",
                        model_name,
                        resp.status_code,
                    )
                    continue
                raise RuntimeError(f"Gemini transient error {resp.status_code}: {last_text}")

            if resp.status_code >= 400:
                raise ValueError(f"Gemini API error {resp.status_code}: {resp.text[:400]}")

            with _GEMINI_COOLDOWN_LOCK:
                _GEMINI_MODEL_COOLDOWNS.pop(model_name, None)
            self.model = model_name
            data = resp.json()
            meta = data.get("usageMetadata", {})
            self._record_usage(
                calls=1,
                input_tokens=int(meta.get("promptTokenCount", 0) or 0),
                output_tokens=int(meta.get("candidatesTokenCount", 0) or 0),
            )
            return data

        if last_status in {429, 500, 502, 503}:
            raise RuntimeError(f"Gemini transient error {last_status}: {last_text}")
        raise ValueError(f"Gemini API error {last_status}: {last_text}")

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        gen_cfg: dict[str, Any] = {"temperature": temperature}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        if max_tokens:
            gen_cfg["maxOutputTokens"] = max_tokens

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }

        data = self._gemini_post_with_model_fallback(payload)
        candidates = data.get("candidates", [])
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        return "\n".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()

    def _call_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float = 0.2,
    ) -> str:
        tokens_limit = max_tokens or settings.ANTHROPIC_MAX_TOKENS
        timeout = settings.ANTHROPIC_TIMEOUT_SECONDS
        api_key = settings.ANTHROPIC_API_KEY.strip()
        model = settings.ANTHROPIC_MODEL.strip()

        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": model,
            "max_tokens": tokens_limit,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        with httpx.Client(timeout=timeout) as client:
            resp = client.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload)

        if resp.status_code in {429, 500, 502, 503, 529}:
            raise RuntimeError(f"Anthropic transient error {resp.status_code}: {resp.text[:300]}")
        if resp.status_code >= 400:
            raise ValueError(f"Anthropic API error {resp.status_code}: {resp.text[:400]}")

        data = resp.json()
        self.usage.calls += 1
        usage = data.get("usage", {})
        self.usage.input_tokens += int(usage.get("input_tokens", 0) or 0)
        self.usage.output_tokens += int(usage.get("output_tokens", 0) or 0)
        parts = [
            b.get("text", "")
            for b in data.get("content", [])
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        return "\n".join(parts).strip()

    def _call_openai_compatible(
        self,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float = 0.2,
        timeout: int = 180,
        json_mode: bool = False,
    ) -> str:
        url = f"{base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if max_tokens:
            payload["max_tokens"] = max_tokens

        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code == 400 and json_mode:
                payload.pop("response_format", None)
                resp = client.post(url, headers=headers, json=payload)

        if resp.status_code in {429, 500, 502, 503}:
            raise RuntimeError(f"LLM transient error {resp.status_code}: {resp.text[:300]}")
        if resp.status_code >= 400:
            raise ValueError(f"LLM API error {resp.status_code}: {resp.text[:400]}")

        data = resp.json()
        usage = data.get("usage", {})
        self._record_usage(
            calls=1,
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
        )
        choices = data.get("choices", [])
        if not choices:
            return ""
        return (choices[0].get("message", {}).get("content", "") or "").strip()


def extract_json_object(raw: str) -> dict[str, Any]:
    """Robustly extract a JSON object from LLM text output."""
    text = (raw or "").strip()
    if not text:
        return {}

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"data": parsed}
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else {"data": parsed}
        except json.JSONDecodeError:
            pass

    # Salvage truncated JSON array responses (e.g. long OCR blocks / translations cut mid-tail)
    arr_start = text.find("[")
    if arr_start != -1:
        salvaged = []
        depth = 0
        obj_start = -1
        in_str = False
        esc = False
        for i, ch in enumerate(text[arr_start:], start=arr_start):
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                if depth == 0:
                    obj_start = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and obj_start != -1:
                    try:
                        item = json.loads(text[obj_start : i + 1])
                        if isinstance(item, dict):
                            salvaged.append(item)
                    except json.JSONDecodeError:
                        pass
                    obj_start = -1
        if salvaged:
            if '"translations"' in text[:arr_start]:
                return {"translations": salvaged}
            return {"blocks": salvaged}

    raise ValueError("LLM response did not contain valid JSON.")
