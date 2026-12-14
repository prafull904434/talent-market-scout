"""Run, pause and resume the graph - shared by the CLI, the web UI and the sample script.

Persistence:
  * checkpointer - one checkpoint per step, keyed by thread_id. A paused run is just a
    thread whose next step is waiting on interrupt(); resuming sends
    Command(resume=value) on the same thread_id, even from a new process (SQLite).
  * store - long-term memory shared by all threads of a user (saved currency).
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.memory import InMemoryStore
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command

from .deps import Deps, build_deps
from .graph import build_graph
from .schemas import MarketBrief
from .state import RunOptions, make_serializer

EventHandler = Callable[[dict[str, str]], None]


@dataclass
class Pause:
    kind: Literal["clarify", "review_plan"]
    payload: dict[str, Any]


@dataclass
class RunResult:
    thread_id: str
    status: Literal["paused", "done"]
    pause: Pause | None = None
    brief: MarketBrief | None = None
    markdown: str | None = None
    events: list[dict[str, str]] = field(default_factory=list)
    usage: dict[str, dict[str, int]] = field(default_factory=dict)  # model -> token counts, this invocation


class ScoutRunner:
    def __init__(self, deps: Deps | None = None, *, persistent: bool = True, data_dir: Path | None = None):
        self.deps = deps or build_deps()
        if persistent:
            directory = Path(data_dir or self.deps.settings.data_dir)
            directory.mkdir(parents=True, exist_ok=True)
            checkpoints = sqlite3.connect(directory / "checkpoints.sqlite", check_same_thread=False)
            memory = sqlite3.connect(directory / "memory.sqlite", check_same_thread=False, isolation_level=None)
            self.checkpointer = SqliteSaver(checkpoints, serde=make_serializer())
            self.store = SqliteStore(memory)
            self.store.setup()
        else:
            self.checkpointer = InMemorySaver(serde=make_serializer())
            self.store = InMemoryStore()
        self.graph = build_graph(self.deps, checkpointer=self.checkpointer, store=self.store)

    def _config(self, thread_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 200,
            "max_concurrency": self.deps.settings.analysis_concurrency,
        }

    def start(
        self,
        request: str,
        *,
        form_details: dict[str, str] | None = None,
        user_id: str = "default",
        review_plan: bool = False,
        thread_id: str | None = None,
        on_event: EventHandler | None = None,
    ) -> RunResult:
        thread_id = thread_id or uuid.uuid4().hex[:12]
        options = RunOptions(user_id=user_id, review_plan=review_plan)
        payload = {"raw_request": request, "form_details": form_details or {}, "run_options": asdict(options)}
        return self._run(payload, thread_id, options, on_event)

    def resume(
        self,
        thread_id: str,
        value: Any,
        *,
        user_id: str | None = None,
        review_plan: bool | None = None,
        on_event: EventHandler | None = None,
    ) -> RunResult:
        """Answer the pending pause. Options not given are taken from how the run was started."""
        started = RunOptions(**(self.state(thread_id).get("run_options") or {}))
        options = RunOptions(
            user_id=started.user_id if user_id is None else user_id,
            review_plan=started.review_plan if review_plan is None else review_plan,
        )
        return self._run(Command(resume=value), thread_id, options, on_event)

    def _run(self, payload: Any, thread_id: str, options: RunOptions, on_event: EventHandler | None) -> RunResult:
        usage = UsageMetadataCallbackHandler()  # token counts of every model call in this invocation
        config = {**self._config(thread_id), "callbacks": [usage]}
        events: list[dict[str, str]] = []
        for mode, chunk in self.graph.stream(payload, config, context=options, stream_mode=["custom", "updates"]):
            if mode == "custom" and isinstance(chunk, dict):
                events.append(chunk)
                if on_event:
                    on_event(chunk)
        result = self.result(thread_id, events)
        result.usage = {model: {k: int(v) for k, v in counts.items() if isinstance(v, int | float)}
                        for model, counts in usage.usage_metadata.items()}
        return result

    def result(self, thread_id: str, events: list[dict[str, str]] | None = None) -> RunResult:
        snapshot = self.graph.get_state(self._config(thread_id))
        interrupts = list(getattr(snapshot, "interrupts", ()) or [])
        if interrupts:
            value = interrupts[0].value
            return RunResult(thread_id, "paused", pause=Pause(value.get("kind", "clarify"), value), events=events or [])
        values = snapshot.values
        return RunResult(thread_id, "done", brief=values.get("brief"), markdown=values.get("brief_markdown"),
                         events=events or [])

    def state(self, thread_id: str) -> dict[str, Any]:
        return self.graph.get_state(self._config(thread_id)).values
