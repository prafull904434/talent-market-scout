"""Long-term memory: user preferences that persist across runs (LangGraph Store).

Checkpoints hold the state of *one* run (thread); the Store holds facts about the
*user* that should outlive any run - currently the reporting currency. Items live
under the namespace ("users", <user_id>, "preferences") so several users can
share one store.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langgraph.store.base import BaseStore

PREFERENCES_KEY = "defaults"


def _namespace(user_id: str) -> tuple[str, ...]:
    return ("users", user_id or "default", "preferences")


def load_preferences(store: BaseStore | None, user_id: str) -> dict[str, Any]:
    if store is None:
        return {}
    item = store.get(_namespace(user_id), PREFERENCES_KEY)
    return dict(item.value) if item else {}


def save_preferences(store: BaseStore | None, user_id: str, **updates: Any) -> None:
    if store is None or not updates:
        return
    current = load_preferences(store, user_id)
    current.update({k: v for k, v in updates.items() if v is not None})
    current["updated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    store.put(_namespace(user_id), PREFERENCES_KEY, current)
