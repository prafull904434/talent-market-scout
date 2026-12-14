"""Adzuna job-search client: retries, rate limiting and a small disk cache.

Failure handling, by HTTP outcome:
  * 200               -> parsed, cached
  * 429 / 5xx / timeout / connection error -> retried with exponential backoff
                         (Retry-After honoured), then AdzunaUnavailableError
  * 401 / 403 / 410   -> AdzunaAuthError immediately (Adzuna uses 410 for bad keys);
                         retrying or broadening cannot fix credentials
  * other 4xx         -> AdzunaBadRequestError (e.g. a location Adzuna cannot parse)

The client is thread-safe: the search tool may run several calls in parallel.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
RESULTS_PER_PAGE = 50  # Adzuna maximum


class AdzunaError(Exception):
    """Base class; `str(exc)` is safe to show to the model and the user."""


class AdzunaAuthError(AdzunaError):
    pass


class AdzunaBadRequestError(AdzunaError):
    pass


class AdzunaUnavailableError(AdzunaError):
    """Rate-limited, timing out or erroring even after retries."""


@dataclass
class SearchResult:
    count: int | None
    results: list[dict[str, Any]]
    cached: bool = False
    attempts: int = 1


class _RateLimiter:
    """Sliding-window limiter: at most `per_minute` requests in any 60 s window."""

    def __init__(self, per_minute: int, sleep: Callable[[float], None], clock: Callable[[], float]):
        self.per_minute = max(1, per_minute)
        self._sleep, self._clock = sleep, clock
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = self._clock()
            while self._calls and now - self._calls[0] >= 60:
                self._calls.popleft()
            if len(self._calls) >= self.per_minute:
                self._sleep(max(0.0, 60 - (now - self._calls[0])))
                self._calls.popleft()
            self._calls.append(self._clock())


class AdzunaClient:
    def __init__(
        self,
        app_id: str,
        app_key: str,
        *,
        http: httpx.Client | None = None,
        timeout_s: float = 20.0,
        max_attempts: int = 4,
        requests_per_minute: int = 20,
        cache_dir: Path | None = None,
        cache_ttl_hours: float = 12.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._app_id, self._app_key = app_id, app_key
        self._http = http or httpx.Client(timeout=httpx.Timeout(timeout_s, connect=10.0))
        self._max_attempts = max(1, max_attempts)
        self._limiter = _RateLimiter(requests_per_minute, sleep, clock)
        self._sleep = sleep
        self._cache_dir = cache_dir if cache_ttl_hours > 0 else None
        self._cache_ttl_s = cache_ttl_hours * 3600

    # -- public ---------------------------------------------------------------

    def search(
        self,
        country: str,
        *,
        page: int = 1,
        what: str | None = None,
        title_only: str | None = None,
        where: str | None = None,
        distance: int | None = None,
        max_days_old: int | None = None,
        sort_by: str = "date",
        results_per_page: int = RESULTS_PER_PAGE,
    ) -> SearchResult:
        params = {
            "what": what,
            "title_only": title_only,
            "where": where,
            "distance": distance,
            "max_days_old": max_days_old,
            "sort_by": sort_by,
            "results_per_page": min(results_per_page, RESULTS_PER_PAGE),
        }
        params = {k: v for k, v in params.items() if v not in (None, "")}
        path = f"{country.lower()}/search/{max(1, page)}"

        if (hit := self._cache_get(path, params)) is not None:
            return SearchResult(count=hit.get("count"), results=hit.get("results") or [], cached=True, attempts=0)
        payload, attempts = self._get(path, params)
        self._cache_put(path, params, payload)
        return SearchResult(count=payload.get("count"), results=payload.get("results") or [], attempts=attempts)

    # -- transport --------------------------------------------------------------

    def _get(self, path: str, params: dict[str, Any]) -> tuple[dict[str, Any], int]:
        query = {"app_id": self._app_id, "app_key": self._app_key, "content-type": "application/json", **params}
        last_problem = "unknown error"
        for attempt in range(1, self._max_attempts + 1):
            self._limiter.acquire()
            retry_after: float | None = None
            try:
                response = self._http.get(f"{BASE_URL}/{path}", params=query)
            except httpx.TimeoutException:
                last_problem = "the request timed out"
            except httpx.TransportError as exc:
                last_problem = f"connection error ({type(exc).__name__})"
            else:
                status = response.status_code
                if status == 200:
                    try:
                        return response.json(), attempt
                    except ValueError:
                        last_problem = "Adzuna returned invalid JSON"
                elif status in (401, 403, 410):
                    raise AdzunaAuthError(
                        f"Adzuna rejected the credentials (HTTP {status}); check ADZUNA_APP_ID / ADZUNA_APP_KEY."
                    )
                elif status == 429 or status >= 500:
                    last_problem = "rate limit reached (HTTP 429)" if status == 429 else f"server error (HTTP {status})"
                    retry_after = _retry_after_seconds(response)
                else:
                    raise AdzunaBadRequestError(f"Adzuna could not process the query (HTTP {status}): {_short(response)}")
            if attempt < self._max_attempts:
                backoff = min(30.0, 1.5 * 2 ** (attempt - 1)) + random.uniform(0, 0.5)
                self._sleep(min(30.0, retry_after) if retry_after is not None else backoff)
        raise AdzunaUnavailableError(f"Adzuna unavailable after {self._max_attempts} attempts: {last_problem}")

    # -- cache -------------------------------------------------------------------

    def _cache_path(self, path: str, params: dict[str, Any]) -> Path | None:
        if not self._cache_dir:
            return None
        key = hashlib.sha256(json.dumps([path, params], sort_keys=True).encode()).hexdigest()[:32]
        return self._cache_dir / f"{key}.json"

    def _cache_get(self, path: str, params: dict[str, Any]) -> dict[str, Any] | None:
        file = self._cache_path(path, params)
        if not file or not file.exists():
            return None
        if time.time() - file.stat().st_mtime > self._cache_ttl_s:
            return None
        try:
            return json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _cache_put(self, path: str, params: dict[str, Any], payload: dict[str, Any]) -> None:
        file = self._cache_path(path, params)
        if not file:
            return
        try:
            file.parent.mkdir(parents=True, exist_ok=True)
            tmp = file.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(file)
        except OSError:
            pass  # caching is best-effort


def _retry_after_seconds(response: httpx.Response) -> float | None:
    try:
        return float(response.headers.get("Retry-After", ""))
    except ValueError:
        return None


def _short(response: httpx.Response) -> str:
    text = response.text.strip().replace("\n", " ")
    return text[:200] or response.reason_phrase
