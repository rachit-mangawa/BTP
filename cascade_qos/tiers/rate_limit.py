from __future__ import annotations

import random
import threading
import time
from typing import Callable, Optional, Tuple, TypeVar

T = TypeVar("T")


class RateLimiter:
    def __init__(self, min_interval_s: float = 0.0) -> None:
        self.min_interval_s = max(0.0, float(min_interval_s))
        self._lock = threading.Lock()
        self._last_call_monotonic: Optional[float] = None

    def wait(self, sleep_fn: Callable[[float], None] = time.sleep) -> float:
        if self.min_interval_s <= 0.0:
            return 0.0
        with self._lock:
            now = time.monotonic()
            slept = 0.0
            if self._last_call_monotonic is not None:
                elapsed = now - self._last_call_monotonic
                remaining = self.min_interval_s - elapsed
                if remaining > 0.0:
                    sleep_fn(remaining)
                    slept = remaining
            self._last_call_monotonic = time.monotonic()
            return slept


def _extract_status_code(exc: BaseException) -> Optional[int]:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        sc = getattr(resp, "status_code", None)
        if isinstance(sc, int):
            return sc
    return None


def is_rate_limit_or_transient_error(exc: BaseException) -> bool:
    status = _extract_status_code(exc)
    if status is not None and (status == 429 or 500 <= status < 600):
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("ratelimit", "toomanyrequests", "resourceexhausted", "serviceunavailable")):
        return True
    msg = str(exc).lower()
    if "429" in msg or "rate limit" in msg or "too many requests" in msg:
        return True
    return False


def execute_with_rate_limit(
    fn: Callable[[], T],
    rate_limiter: Optional[RateLimiter] = None,
    max_retries: int = 5,
    backoff_base_s: float = 2.0,
    backoff_max_s: float = 60.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Tuple[T, float, float, int]:
    overhead_s = 0.0
    retries = 0
    for attempt in range(max_retries + 1):
        if rate_limiter is not None:
            overhead_s += rate_limiter.wait(sleep_fn=sleep_fn)
        t_call = time.perf_counter()
        try:
            result = fn()
            inference_s = time.perf_counter() - t_call
            return result, inference_s, overhead_s, retries
        except Exception as exc:
            failed_s = time.perf_counter() - t_call
            overhead_s += failed_s
            if attempt >= max_retries or not is_rate_limit_or_transient_error(exc):
                raise
            retries += 1
            delay = min(backoff_max_s, backoff_base_s * (2 ** attempt))
            jitter = random.uniform(0.0, 0.25 * delay)
            sleep_for = min(backoff_max_s, delay + jitter)
            sleep_fn(sleep_for)
            overhead_s += sleep_for
    raise RuntimeError("retry loop exited unexpectedly")


def retry_on_rate_limit(
    fn: Callable[[], T],
    max_retries: int = 5,
    backoff_base_s: float = 2.0,
    backoff_max_s: float = 60.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    result, _, _, _ = execute_with_rate_limit(
        fn,
        rate_limiter=None,
        max_retries=max_retries,
        backoff_base_s=backoff_base_s,
        backoff_max_s=backoff_max_s,
        sleep_fn=sleep_fn,
    )
    return result
