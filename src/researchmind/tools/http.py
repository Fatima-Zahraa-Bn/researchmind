"""Shared HTTP helper: disk cache, per-host rate limiting, retries with backoff, timeouts."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from researchmind.utils.exceptions import ToolError
from researchmind.utils.logging import get_logger

log = get_logger("http")


class CachedHttpClient:
    def __init__(
        self,
        cache_dir: str | Path | None = None,
        timeout_s: float = 30,
        max_retries: int = 3,
        min_interval_s: float = 1.0,
        user_agent: str = "ResearchMind/0.1 (research prototype)",
    ):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.min_interval_s = min_interval_s
        self.headers = {"User-Agent": user_agent}
        self._last_call: dict[str, float] = {}
        self._lock = threading.Lock()

    def _cache_path(self, url: str, params: dict[str, Any] | None) -> Path | None:
        if not self.cache_dir:
            return None
        key = url + "?" + json.dumps(params or {}, sort_keys=True)
        return self.cache_dir / (hashlib.sha1(key.encode()).hexdigest() + ".txt")

    def _throttle(self, host: str) -> None:
        with self._lock:
            wait = self.min_interval_s - (time.monotonic() - self._last_call.get(host, 0.0))
            if wait > 0:
                time.sleep(wait)
            self._last_call[host] = time.monotonic()

    def get_text(self, url: str, params: dict[str, Any] | None = None) -> str:
        cache = self._cache_path(url, params)
        if cache and cache.exists():
            return cache.read_text()
        host = urlparse(url).netloc
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            self._throttle(host)
            try:
                r = httpx.get(url, params=params, headers=self.headers, timeout=self.timeout_s,
                              follow_redirects=True)
                if r.status_code == 429 or r.status_code >= 500:
                    raise httpx.HTTPStatusError(f"status {r.status_code}", request=r.request,
                                                response=r)
                r.raise_for_status()
                if cache:
                    cache.write_text(r.text)
                return r.text
            except httpx.HTTPError as exc:
                last_exc = exc
                log.warning("http retry", extra={"data": {"url": url, "attempt": attempt,
                                                          "err": str(exc)}})
                time.sleep(min(2 ** (attempt + 1), 16))
        raise ToolError(f"GET {url} failed after {self.max_retries} attempts: {last_exc}")

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        return json.loads(self.get_text(url, params))
