"""Human-readable progress events, streamed to the CLI/UI via LangGraph's custom stream mode."""

from __future__ import annotations

from langgraph.config import get_stream_writer


def emit(stage: str, text: str) -> None:
    """Send a progress line to whoever is streaming the run (no-op outside a streamed run)."""
    try:
        writer = get_stream_writer()
    except Exception:  # called outside a graph run (e.g. unit tests of a helper)
        return
    writer({"stage": stage, "text": text})
