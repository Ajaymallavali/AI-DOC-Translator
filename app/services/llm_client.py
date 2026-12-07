"""Unified LLM client supporting Gemini, local Ollama, OpenAI-compatible, and Anthropic APIs."""
from __future__ import annotations

import base64
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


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

    @property
    def is_configured(self) -> bool:
        return self.provider is not None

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
                    data = resp.json()
                    self.usage.calls += 1
                    parts = [b.get("text", "") for b in data.get("content", []) if isinstance(b, dict) and b.get("type") == "text"]
                    return extract_json_object("\n".join(parts).strip())

                # OpenAI / Ollama vision chat completions
                base_url = settings.OLLAMA_BASE_URL if self.provider == "ollama" else settings.OPENAI_BASE_URL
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

        if self.usage.calls >= settings.MAX_LLM_CALLS_PER_JOB:
            raise RuntimeError(
                f"LLM call budget exceeded ({settings.MAX_LLM_CALLS_PER_JOB} calls max per job)."
            )

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                if self.provider == "gemini":
                    return self._call_gemini(
                        system_prompt, user_prompt, max_tokens=max_tokens, temperature=temperature
                    )
                if self.provider == "ollama":
                    return self._call_openai_compatible(
                        base_url=settings.OLLAMA_BASE_URL,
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
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"LLM request failed: {last_err}")

    def _gemini_post_with_model_fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Post to Gemini generateContent with automatic fallback if a configured model alias returns 404."""
        api_key = settings.GEMINI_API_KEY.strip()
        primary = (self.model if self.provider == "gemini" and self.model != "none" else settings.GEMINI_MODEL).strip()
        candidates = [primary]
        for alt in (
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-3.5-flash",
            "gemini-flash-latest",
        ):
            if alt not in candidates:
                candidates.append(alt)

        resp = None
        for idx, model_name in enumerate(candidates):
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
                f"?key={api_key}"
            )
            with httpx.Client(timeout=settings.GEMINI_TIMEOUT_SECONDS) as client:
                resp = client.post(url, json=payload)
            if resp.status_code in {404, 503} and idx + 1 < len(candidates):
                logger.warning(
                    "Gemini model '%s' returned %s; trying fallback model.",
                    model_name,
                    resp.status_code,
                )
                continue
            if resp.status_code in {429, 500, 502, 503}:
                raise RuntimeError(f"Gemini transient error {resp.status_code}: {resp.text[:300]}")
            if resp.status_code >= 400:
                raise ValueError(f"Gemini API error {resp.status_code}: {resp.text[:400]}")
            self.model = model_name
            data = resp.json()
            self.usage.calls += 1
            meta = data.get("usageMetadata", {})
            self.usage.input_tokens += int(meta.get("promptTokenCount", 0) or 0)
            self.usage.output_tokens += int(meta.get("candidatesTokenCount", 0) or 0)
            return data

        raise ValueError(f"Gemini API error {resp.status_code if resp else 404}: {resp.text[:400] if resp else ''}")

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float = 0.2,
    ) -> str:
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if max_tokens:
            payload["generationConfig"]["maxOutputTokens"] = max_tokens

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
        self.usage.calls += 1
        usage = data.get("usage", {})
        self.usage.input_tokens += int(usage.get("prompt_tokens", 0) or 0)
        self.usage.output_tokens += int(usage.get("completion_tokens", 0) or 0)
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
