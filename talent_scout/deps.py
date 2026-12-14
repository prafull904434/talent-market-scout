"""Dependency container: everything a node needs from the outside world.

Nodes receive `Deps` explicitly (bound with functools.partial in graph.py), so
tests can swap in a fake LLM and a fake Adzuna transport without patching.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .adzuna import AdzunaClient
from .analytics.salary import FxProvider
from .config import Settings
from .llm import LLMFactory


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass
class Deps:
    settings: Settings
    llm: LLMFactory
    adzuna: AdzunaClient
    fx: FxProvider = field(default_factory=FxProvider)
    clock: Callable[[], datetime] = utc_now


def build_deps(settings: Settings | None = None) -> Deps:
    settings = settings or Settings.from_env()
    adzuna = AdzunaClient(
        settings.adzuna_app_id or "",
        settings.adzuna_app_key or "",
        timeout_s=settings.adzuna_timeout_s,
        max_attempts=settings.adzuna_max_attempts,
        requests_per_minute=settings.adzuna_requests_per_minute,
        cache_dir=settings.cache_dir,
        cache_ttl_hours=settings.cache_ttl_hours,
    )
    return Deps(settings=settings, llm=LLMFactory(settings), adzuna=adzuna)
