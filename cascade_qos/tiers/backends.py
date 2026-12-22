"""LLM backend implementations (Anthropic, OpenAI-compatible, Ollama, Mock) and config factory."""
from __future__ import annotations

import os
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests

from cascade_qos.config import LLMConfig, RateLimitConfig
from cascade_qos.tiers.rate_limit import RateLimiter, execute_with_rate_limit
from cascade_qos.types import LLMBackend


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
    ):
        import openai

        key = api_key or os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"No API key found. Set {api_key_env}.")
        self._client = openai.OpenAI(api_key=key, base_url=base_url, timeout=timeout)
        self.model = model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.rate_limiter = rate_limiter
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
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
            kwargs["response_format"] = {"type": "json_object"}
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


_OPENAI_COMPAT_DEFAULTS: Dict[str, Tuple[Optional[str], str, str]] = {
    "nvidia_nim": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", "meta/llama-3.3-70b-instruct"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.5-flash"),
    "openai": (None, "OPENAI_API_KEY", "gpt-4o-mini"),
}


def build_backend_from_config(
    config: dict | LLMConfig,
    rate_limit: Optional[RateLimitConfig] = None,
) -> LLMBackend:
    cfg = asdict(config) if isinstance(config, LLMConfig) else dict(config)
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
        )
    if provider == "mock":
        return MockBackend(fixed_response=cfg.get("fixed_response") or "{}")
    raise ValueError(f"unknown llm provider: {provider!r}")
