"""Read-only HTTP client with an on-disk cache, so backtests replay recorded data.

Resolved markets never change, so cached responses are reused indefinitely. Delete
`.cache/http` to force a refetch.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

USER_AGENT = "council-backtest/0.1"  # generic; no personal details


class CachedHttp:
    def __init__(self, cache_dir: Path, min_interval_s: float = 0.08, offline: bool = False,
                 host_intervals: dict[str, float] | None = None):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_s = min_interval_s
        # Kalshi's public read limit is tighter than Polymarket's; stay well under it.
        self.host_intervals = host_intervals or {
            "api.elections.kalshi.com": 0.15,
            "mesonet.agron.iastate.edu": 0.3,  # free university archive: be gentle
            "api.stlouisfed.org": 0.6,  # FRED allows 120 requests/minute
        }
        self.offline = offline
        self._session = requests.Session()
        self._session.headers["User-Agent"] = USER_AGENT
        self._lock = threading.Lock()
        self._last: dict[str, float] = {}
        self._pause_until: dict[str, float] = {}

    def _key(self, url: str, params: dict[str, Any] | None, suffix: str = ".json") -> Path:
        blob = json.dumps([url, sorted((params or {}).items())], default=str)
        return self.cache_dir / (hashlib.sha256(blob.encode()).hexdigest()[:32] + suffix)

    def get_json(self, url: str, params: dict[str, Any] | None = None, retries: int = 4) -> Any:
        return json.loads(self._fetch(url, params, retries, ".json"))

    def get_text(self, url: str, params: dict[str, Any] | None = None, retries: int = 4) -> str:
        """For CSV endpoints (FRED/ALFRED)."""
        return self._fetch(url, params, retries, ".txt")

    def _fetch(self, url: str, params: dict[str, Any] | None, retries: int, suffix: str) -> str:
        path = self._key(url, params, suffix)
        if path.exists():
            return path.read_text(encoding="utf-8")
        if self.offline:
            raise LookupError(f"offline and not cached: {_where(url)}")
        miss = path.with_suffix(".404")
        if miss.exists():
            raise LookupError(f"404 (cached) from {_where(url)}")
        host = urlsplit(url).netloc
        interval = self.host_intervals.get(host, self.min_interval_s)
        delay = 1.0
        for attempt in range(retries + 1):
            with self._lock:
                # One shared clock per host, plus a shared pause after any 429, so
                # parallel threads back off together instead of hammering the API.
                now = time.monotonic()
                wait = max(self._last.get(host, 0.0) + interval, self._pause_until.get(host, 0.0)) - now
                if wait > 0:
                    time.sleep(wait)
                self._last[host] = time.monotonic()
            try:
                resp = self._session.get(url, params=params, timeout=30)
            except requests.RequestException as exc:
                if attempt == retries:
                    # Never echo the query string: it can hold an API key.
                    raise ConnectionError(f"{type(exc).__name__} from {_where(url)}") from None
                time.sleep(delay)
                delay *= 2
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == retries:
                    raise ConnectionError(f"HTTP {resp.status_code} from {_where(url)}")
                retry_after = resp.headers.get("Retry-After")
                pause = float(retry_after) if retry_after and retry_after.replace(".", "").isdigit() else delay
                with self._lock:
                    self._pause_until[host] = max(self._pause_until.get(host, 0.0), time.monotonic() + pause)
                delay *= 2
                continue
            if resp.status_code == 404:
                miss.write_text("", encoding="utf-8")
                raise LookupError(f"404 from {_where(url)}")
            if resp.status_code >= 400:
                raise LookupError(f"HTTP {resp.status_code} from {_where(url)}")
            text = resp.text
            if suffix == ".json":
                json.loads(text)  # don't cache a broken body
            path.write_text(text, encoding="utf-8")
            return text
        raise RuntimeError("unreachable")


def _where(url: str) -> str:
    """Host and path only, for error messages (no query string, so no keys)."""
    parts = urlsplit(url)
    return f"{parts.netloc}{parts.path}"
