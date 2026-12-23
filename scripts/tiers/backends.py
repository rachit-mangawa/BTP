"""LLM backend implementations (Anthropic, OpenAI-compatible, Ollama, Mock) and config factory."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests

from scripts.config import LLMConfig, RateLimitConfig
from scripts.tiers.rate_limit import RateLimiter, execute_with_rate_limit
from scripts.types import LLMBackend


class AnthropicBackend:
    def __init__(
        self,
        model: str = "claude-haiku-4-5-20251001",
        api_key: Optional[str] = None,
        api_key_env: str = "ANTHROPIC_API_KEY",
        max_tokens: int = 1000,
        temperature: float = 0.0,
        timeout: float = 120.0,
        rate_limiter: Optional[RateLimiter] = None,
        max_retries: int = 5,
        backoff_base_s: float = 2.0,
        backoff_max_s: float = 60.0,
        enable_thinking: bool = False,
    ):
        import anthropic

        key = api_key or os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"No Anthropic API key found. Set {api_key_env}.")
        self._client = anthropic.Anthropic(api_key=key, timeout=timeout)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.rate_limiter = rate_limiter
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.enable_thinking = bool(enable_thinking)
        self.last_overhead_seconds: float = 0.0
        self.last_retry_count: int = 0

    def complete(self, system_prompt: str, user_prompt: str, json_schema: dict | None = None) -> Tuple[str, dict]:
        resp, _, overhead_s, retry_count = execute_with_rate_limit(
            lambda: self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            ),
            rate_limiter=self.rate_limiter,
            max_retries=self.max_retries,
            backoff_base_s=self.backoff_base_s,
            backoff_max_s=self.backoff_max_s,
        )
        self.last_overhead_seconds = overhead_s
        self.last_retry_count = retry_count
        text = "".join(block.text for block in resp.content if getattr(block, "type", None) == "text")
        usage = {
            "prompt_tokens": resp.usage.input_tokens if hasattr(resp, "usage") else 0,
            "completion_tokens": resp.usage.output_tokens if hasattr(resp, "usage") else 0,
        }
        return text, usage


class OpenAIBackend:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: Optional[str] = None,
        max_tokens: int = 1000,
        temperature: float = 0.0,
        timeout: float = 120.0,
        rate_limiter: Optional[RateLimiter] = None,
        max_retries: int = 5,
        backoff_base_s: float = 2.0,
        backoff_max_s: float = 60.0,
        enable_thinking: bool = False,
    ):
        import openai

        key = api_key or os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"No API key found. Set {api_key_env}.")
        self._client = openai.OpenAI(api_key=key, base_url=base_url, timeout=timeout, max_retries=0)
        self.model = model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.rate_limiter = rate_limiter
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.enable_thinking = bool(enable_thinking)
        self.last_overhead_seconds: float = 0.0
        self.last_retry_count: int = 0

    def complete(self, system_prompt: str, user_prompt: str, json_schema: dict | None = None) -> Tuple[str, dict]:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "cascade_qos_output", "strict": True, "schema": json_schema},
            }
        if self.enable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}
        try:
            resp, _, overhead_s, retry_count = execute_with_rate_limit(
                lambda: self._client.chat.completions.create(**kwargs),
                rate_limiter=self.rate_limiter,
                max_retries=self.max_retries,
                backoff_base_s=self.backoff_base_s,
                backoff_max_s=self.backoff_max_s,
            )
        except Exception as exc:
            if "response_format" in kwargs and "400" in str(exc):
                if kwargs["response_format"].get("type") == "json_schema":
                    kwargs["response_format"] = {"type": "json_object"}
                    try:
                        resp, _, overhead_s, retry_count = execute_with_rate_limit(
                            lambda: self._client.chat.completions.create(**kwargs),
                            rate_limiter=self.rate_limiter,
                            max_retries=self.max_retries,
                            backoff_base_s=self.backoff_base_s,
                            backoff_max_s=self.backoff_max_s,
                        )
                    except Exception as exc2:
                        if "400" not in str(exc2):
                            raise
                        kwargs.pop("response_format", None)
                        resp, _, overhead_s, retry_count = execute_with_rate_limit(
                            lambda: self._client.chat.completions.create(**kwargs),
                            rate_limiter=self.rate_limiter,
                            max_retries=self.max_retries,
                            backoff_base_s=self.backoff_base_s,
                            backoff_max_s=self.backoff_max_s,
                        )
                else:
                    kwargs.pop("response_format", None)
                    resp, _, overhead_s, retry_count = execute_with_rate_limit(
                        lambda: self._client.chat.completions.create(**kwargs),
                        rate_limiter=self.rate_limiter,
                        max_retries=self.max_retries,
                        backoff_base_s=self.backoff_base_s,
                        backoff_max_s=self.backoff_max_s,
                    )
            else:
                raise
        self.last_overhead_seconds = overhead_s
        self.last_retry_count = retry_count
        text = resp.choices[0].message.content or ""
        usage = {
            "prompt_tokens": resp.usage.prompt_tokens if hasattr(resp, "usage") and resp.usage else 0,
            "completion_tokens": resp.usage.completion_tokens if hasattr(resp, "usage") and resp.usage else 0,
        }
        return text, usage


class OllamaBackend:
    def __init__(
        self,
        model: str = "qwen2.5:1.5b",
        host: Optional[str] = None,
        temperature: float = 0.0,
        timeout: float = 300.0,
        rate_limiter: Optional[RateLimiter] = None,
        max_retries: int = 5,
        backoff_base_s: float = 2.0,
        backoff_max_s: float = 60.0,
        enable_thinking: bool = False,
    ):
        self.model = model
        resolved_host = host or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434"
        self.host = resolved_host.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout
        self.rate_limiter = rate_limiter
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.enable_thinking = bool(enable_thinking)
        self.last_overhead_seconds: float = 0.0
        self.last_retry_count: int = 0
        self._session = requests.Session()

    def complete(self, system_prompt: str, user_prompt: str, json_schema: dict | None = None) -> Tuple[str, dict]:
        schema = json_schema if json_schema is not None else {
            "type": "object",
            "properties": {
                "weights": {"type": "object", "additionalProperties": {"type": "number"}},
                "strategy": {"type": "string"},
                "justification": {"type": "string"},
            },
            "required": ["weights", "strategy", "justification"],
        }

        def _post() -> dict:
            resp = self._session.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "options": {"temperature": self.temperature},
                    "format": schema,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()

        data, _, overhead_s, retry_count = execute_with_rate_limit(
            _post,
            rate_limiter=self.rate_limiter,
            max_retries=self.max_retries,
            backoff_base_s=self.backoff_base_s,
            backoff_max_s=self.backoff_max_s,
        )
        self.last_overhead_seconds = overhead_s
        self.last_retry_count = retry_count
        text = data.get("message", {}).get("content", "")
        usage = {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
        }
        return text, usage


class MockBackend:
    def __init__(
        self,
        fixed_response: Optional[str] = None,
        responses: Optional[Sequence[str]] = None,
        responder: Optional[Callable[[str, str], str]] = None,
    ):
        if sum(x is not None for x in (fixed_response, responses, responder)) != 1:
            raise ValueError("MockBackend requires exactly one of fixed_response, responses, or responder")
        self._fixed_response = fixed_response
        self._responses: List[str] = list(responses) if responses is not None else []
        self._responder = responder
        self._call_count = 0

    def complete(self, system_prompt: str, user_prompt: str, json_schema: dict | None = None) -> Tuple[str, dict]:
        self._call_count += 1
        usage = {"prompt_tokens": 10, "completion_tokens": 20}
        if self._responder is not None:
            return self._responder(system_prompt, user_prompt), usage
        if self._fixed_response is not None:
            return self._fixed_response, usage
        idx = min(self._call_count - 1, len(self._responses) - 1)
        return self._responses[idx], usage


class FallbackBackend:
    """Tries backends in order with per-minute RPM quota switching and zero artificial sleep."""

    def __init__(
        self,
        backends: Sequence[LLMBackend],
        rpm_limits: Optional[Sequence[Optional[int]]] = None,
        window_seconds: float = 60.0,
    ):
        if not backends:
            raise ValueError("FallbackBackend requires at least one backend")
        self._backends = list(backends)
        limits = list(rpm_limits) if rpm_limits is not None else [None] * len(self._backends)
        self._rpm_limits: List[Optional[int]] = [int(x) if x is not None and x > 0 else None for x in limits]
        self._window_s = float(window_seconds)
        self._lock = threading.Lock()
        self._window_starts: List[float] = [0.0] * len(self._backends)
        self._remaining: List[Optional[int]] = [lim for lim in self._rpm_limits]
        self.last_overhead_seconds: float = 0.0
        self.last_retry_count: int = 0

    def _acquire_slot(self, idx: int) -> Tuple[bool, float]:
        """Return (acquired, wait_seconds_if_exhausted) under lock."""
        lim = self._rpm_limits[idx]
        if lim is None:
            return True, 0.0
        now = time.monotonic()
        if self._window_starts[idx] == 0.0 or (now - self._window_starts[idx]) >= self._window_s:
            self._window_starts[idx] = now
            self._remaining[idx] = lim
        rem = self._remaining[idx]
        assert rem is not None
        if rem > 0:
            self._remaining[idx] = rem - 1
            return True, 0.0
        wait_s = max(0.0, self._window_s - (now - self._window_starts[idx]))
        return False, wait_s

    def complete(self, system_prompt: str, user_prompt: str, json_schema: dict | None = None) -> Tuple[str, dict]:
        last_exc: Optional[Exception] = None
        for _attempt in range(2):
            min_wait: Optional[float] = None
            for idx, be in enumerate(self._backends):
                with self._lock:
                    ok, wait_s = self._acquire_slot(idx)
                if not ok:
                    min_wait = wait_s if min_wait is None else min(min_wait, wait_s)
                    continue
                try:
                    text, usage = be.complete(system_prompt, user_prompt, json_schema=json_schema)
                    self.last_overhead_seconds = float(getattr(be, "last_overhead_seconds", 0.0))
                    self.last_retry_count = int(getattr(be, "last_retry_count", 0)) + idx
                    return text, usage
                except Exception as exc:
                    print(
                        f"[FallbackBackend] {getattr(be, 'model', type(be).__name__)} failed ({type(exc).__name__}): {exc}",
                        flush=True,
                    )
                    last_exc = exc
            if last_exc is not None:
                raise last_exc
            if min_wait is not None and min_wait > 0.0:
                time.sleep(min_wait)
        raise RuntimeError("No backend available in FallbackBackend")


_OPENAI_COMPAT_DEFAULTS: Dict[str, Tuple[Optional[str], str, str]] = {
    "nvidia_nim": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", "meta/llama-3.3-70b-instruct"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.5-flash"),
    "openai": (None, "OPENAI_API_KEY", "gpt-4o-mini"),
}


def _build_single_backend(
    cfg: Dict[str, Any],
    rate_limit: Optional[RateLimitConfig] = None,
) -> LLMBackend:
    provider = str(cfg.get("provider", "mock")).lower()
    rl = RateLimiter(rate_limit.tier2_min_interval_s) if rate_limit is not None else None
    max_retries = rate_limit.max_retries if rate_limit is not None else 5
    backoff_base_s = rate_limit.backoff_base_s if rate_limit is not None else 2.0
    backoff_max_s = rate_limit.backoff_max_s if rate_limit is not None else 60.0
    timeout_s = float(cfg.get("timeout_s") or 120.0)

    if provider == "anthropic":
        return AnthropicBackend(
            model=cfg.get("model") or "claude-haiku-4-5-20251001",
            api_key=cfg.get("api_key"),
            api_key_env=cfg.get("api_key_env") or "ANTHROPIC_API_KEY",
            max_tokens=cfg.get("max_tokens", 1000),
            temperature=cfg.get("temperature", 0.0),
            timeout=timeout_s,
            rate_limiter=rl,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            backoff_max_s=backoff_max_s,
            enable_thinking=bool(cfg.get("enable_thinking", False)) and provider == "nvidia_nim",
        )
    if provider in _OPENAI_COMPAT_DEFAULTS:
        def_url, def_env, def_model = _OPENAI_COMPAT_DEFAULTS[provider]
        base_url = cfg.get("base_url") or def_url
        api_key_env = cfg.get("api_key_env") or def_env
        return OpenAIBackend(
            model=cfg.get("model") or def_model,
            api_key=cfg.get("api_key"),
            api_key_env=api_key_env,
            base_url=base_url,
            max_tokens=cfg.get("max_tokens", 1000),
            temperature=cfg.get("temperature", 0.0),
            timeout=timeout_s,
            rate_limiter=rl,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            backoff_max_s=backoff_max_s,
            enable_thinking=bool(cfg.get("enable_thinking", False)) and provider == "nvidia_nim",
        )
    if provider == "ollama":
        return OllamaBackend(
            model=cfg.get("model") or "qwen2.5:1.5b",
            host=cfg.get("host") or cfg.get("base_url"),
            temperature=cfg.get("temperature", 0.0),
            timeout=timeout_s,
            rate_limiter=rl,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            backoff_max_s=backoff_max_s,
            enable_thinking=bool(cfg.get("enable_thinking", False)) and provider == "nvidia_nim",
        )
    if provider == "mock":
        return MockBackend(fixed_response=cfg.get("fixed_response") or "{}")
    raise ValueError(f"unknown llm provider: {provider!r}")


def build_backend_from_config(
    config: dict | LLMConfig,
    rate_limit: Optional[RateLimitConfig] = None,
) -> LLMBackend:
    cfg = asdict(config) if isinstance(config, LLMConfig) else dict(config)
    chain_cfgs = cfg.get("fallback_chain") or []
    if not chain_cfgs:
        return _build_single_backend(cfg, rate_limit=rate_limit)

    backends: List[LLMBackend] = []
    rpm_limits: List[Optional[int]] = []
    for entry in [cfg, *chain_cfgs]:
        merged = {**cfg, **entry}
        merged.pop("fallback_chain", None)
        rpm_val = entry.get("rpm_limit")
        try:
            backends.append(_build_single_backend(merged, rate_limit=rate_limit))
            rpm_limits.append(int(rpm_val) if rpm_val is not None else None)
        except ValueError:
            continue
    if not backends:
        return _build_single_backend(cfg, rate_limit=rate_limit)
    if len(backends) == 1 and rpm_limits[0] is None:
        return backends[0]
    return FallbackBackend(backends, rpm_limits=rpm_limits)
