from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from fakes import NOW, FakeAdzuna, FakeBrain, FakeFactory, adzuna_http

from talent_scout.adzuna import AdzunaClient
from talent_scout.analytics.salary import FxProvider
from talent_scout.config import Settings
from talent_scout.deps import Deps
from talent_scout.runner import ScoutRunner


def fake_deps(data_dir: Path, brain: FakeBrain | None = None, adzuna: FakeAdzuna | None = None,
              **overrides) -> Deps:
    """Deps wired to the scripted model and the synthetic Adzuna transport (no network, fixed clock)."""
    brain = brain or FakeBrain()
    adzuna = adzuna or FakeAdzuna()
    settings = replace(Settings(), cache_ttl_hours=0, data_dir=data_dir, **overrides)
    client = AdzunaClient("test-id", "test-key", http=adzuna_http(adzuna), cache_ttl_hours=0,
                          sleep=lambda s: None, requests_per_minute=1000)
    return Deps(settings=settings, llm=FakeFactory(brain, settings), adzuna=client,
                fx=FxProvider(live=False), clock=lambda: NOW)


@pytest.fixture
def make_runner(tmp_path):
    """Build a runner wired to the fake model and fake Adzuna transport."""

    def factory(*, brain: FakeBrain | None = None, adzuna: FakeAdzuna | None = None, persistent: bool = False,
                data_dir: Path | None = None, **overrides) -> tuple[ScoutRunner, FakeBrain, FakeAdzuna]:
        brain = brain or FakeBrain()
        adzuna = adzuna or FakeAdzuna()
        deps = fake_deps(data_dir or tmp_path, brain, adzuna, **overrides)
        return ScoutRunner(deps, persistent=persistent, data_dir=data_dir or tmp_path), brain, adzuna

    return factory
