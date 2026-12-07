"""Redis-backed (with in-memory fallback) sliding-window rate limiter."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Callable

from fastapi import HTTPException, Request

from app.core.config import settings

_lock = threading.Lock()
_memory_buckets: dict[str, deque[float]] = defaultdict(deque)
_redis_client = None


def _get_redis():
    global _redis_client
    if not settings.USE_CELERY:
        return None
    if _redis_client is not None:
        return _redis_client
    try:
        import redis

        client = redis.Redis(
            host=settings.REDIS_HOST,
            port=settings.REDIS_PORT,
            db=settings.REDIS_DB,
            socket_connect_timeout=0.5,
            socket_timeout=0.5,
        )
        client.ping()
        _redis_client = client
        return _redis_client
    except Exception:
        return None


def reset_rate_limits() -> None:
    """Clear in-memory rate limit buckets (used in tests)."""
    with _lock:
        _memory_buckets.clear()


def check_rate_limit(key: str, max_requests: int, window_seconds: int = 60) -> None:
    """Raise HTTP 429 if key exceeds max_requests within window_seconds."""
    if not settings.RATE_LIMIT_ENABLED:
        return

    r = _get_redis()
    if r is not None:
        try:
            rkey = f"ratelimit:{key}:{int(time.time() // window_seconds)}"
            count = r.incr(rkey)
            if count == 1:
                r.expire(rkey, window_seconds)
            if count > max_requests:
                raise HTTPException(
                    status_code=429,
                    detail="Too many requests. Please slow down and try again shortly.",
                    headers={"Retry-After": str(window_seconds)},
                )
            return
        except HTTPException:
            raise
        except Exception:
            pass

    now = time.monotonic()
    cutoff = now - window_seconds
    with _lock:
        if len(_memory_buckets) > 1000:
            stale_keys = [k for k, q in _memory_buckets.items() if not q or q[-1] <= cutoff]
            for k in stale_keys:
                del _memory_buckets[k]

        dq = _memory_buckets[key]
        while dq and dq[0] <= cutoff:
            dq.popleft()
        if len(dq) >= max_requests:
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please slow down and try again shortly.",
                headers={"Retry-After": str(window_seconds)},
            )
        dq.append(now)


def rate_limit_dependency(bucket: str, max_requests_getter: Callable[[], int], window_seconds: int = 60):
    """FastAPI dependency enforcing per-IP rate limits."""

    async def _dep(request: Request) -> None:
        client_ip = request.client.host if request.client else "unknown"
        check_rate_limit(
            key=f"{bucket}:{client_ip}",
            max_requests=max_requests_getter(),
            window_seconds=window_seconds,
        )

    return _dep
