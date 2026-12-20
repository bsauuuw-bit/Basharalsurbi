
from collections import OrderedDict, deque
import threading
import time

from fastapi import HTTPException, Request


class InMemoryRateLimiter:
    def __init__(
        self,
        cleanup_interval_seconds: int = 120,
        max_keys: int = 10_000,
    ) -> None:
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()
        self._cleanup_interval = max(10, cleanup_interval_seconds)
        self._max_keys = max(1, max_keys)
        self._last_cleanup = time.monotonic()

    def _evict_overflow_locked(self) -> None:
        while len(self._buckets) > self._max_keys:
            self._buckets.popitem(last=False)

    def _cleanup_locked(
        self,
        now: float,
        max_window_seconds: int = 3600,
    ) -> None:
        if (now - self._last_cleanup) < self._cleanup_interval:
            return

        stale_keys = [
            key
            for key, bucket in self._buckets.items()
            if not bucket
            or (now - bucket[-1]) > max_window_seconds
        ]

        for key in stale_keys:
            self._buckets.pop(key, None)

        self._evict_overflow_locked()
        self._last_cleanup = now

    def check(
        self,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> None:
        now = time.monotonic()

        with self._lock:
            self._cleanup_locked(
                now,
                max_window_seconds=max(window_seconds * 2, 300),
            )

            bucket = self._buckets.get(key)

            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket
            else:
                self._buckets.move_to_end(key)

            while bucket and (now - bucket[0]) > window_seconds:
                bucket.popleft()

            if len(bucket) >= limit:
                retry_after = (
                    max(1, int(window_seconds - (now - bucket[0])))
                    if bucket
                    else window_seconds
                )

                raise HTTPException(
                    status_code=429,
                    detail="تم تجاوز الحد المسموح من الطلبات. يرجى المحاولة بعد قليل.",
                    headers={"Retry-After": str(retry_after)},
                )

            bucket.append(now)
            self._evict_overflow_locked()

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._last_cleanup = time.monotonic()


rate_limiter = InMemoryRateLimiter()


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")

    if forwarded:
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return first_ip

    return request.client.host if request.client else "unknown"
