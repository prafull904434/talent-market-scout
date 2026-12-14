"""A readable record of one run: the questions asked, the answers given, and the progress log.

Shared by the CLI and scripts/generate_samples.py; written next to the brief as transcript.md.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .runner import Pause, RunResult


class Transcript:
    def __init__(self, request: str, thread_id: str | None = None) -> None:
        self.request = request
        self.thread_id = thread_id
        self.started = datetime.now(UTC)
        self.rounds: list[list[str]] = []  # clarification rounds, already formatted
        self.reviews: list[str] = []
        self.log: list[str] = []
        self.outcome: str | None = None
        self.usage: dict[str, dict[str, int]] = {}

    def events(self, result: RunResult) -> None:
        self.thread_id = self.thread_id or result.thread_id
        self.log += [f"- [{e.get('stage', '')}] {e.get('text', '')}" for e in result.events]
        for model, counts in result.usage.items():
            total = self.usage.setdefault(model, {})
            for key, value in counts.items():
                total[key] = total.get(key, 0) + value

    def usage_line(self) -> str | None:
        if not self.usage:
            return None
        parts = [f"`{model}` {c.get('input_tokens', 0):,} in / {c.get('output_tokens', 0):,} out"
                 for model, c in sorted(self.usage.items())]
        return "Model tokens: " + "; ".join(parts)

    def answered(self, pause: Pause, answer: Any) -> None:
        if pause.kind == "clarify":
            questions = pause.payload["questions"]
            lines = [f"### Round {pause.payload['round']} of {pause.payload['max_rounds']}"]
            for i, q in enumerate(questions):
                given = _answer_for(answer, i, q["field"])
                options = f" *(options offered: {', '.join(q['options'])})*" if q.get("options") else ""
                lines.append(f"{i + 1}. **{q['question']}**{options}\n   → {given or '(no answer - agent decides)'}")
            self.rounds.append(lines)
        else:
            self.reviews.append(f"- Proposed: {pause.payload['summary']}\n  Decision: `{json.dumps(answer)}`")

    def finished(self, result: RunResult) -> None:
        brief = result.brief
        if brief is None:
            self.outcome = "The run ended without a brief."
            return
        outlook = f"{brief.hiring_outlook.rating} - {brief.hiring_outlook.reason}" if brief.hiring_outlook else "-"
        self.outcome = (f"Status **{brief.status}** · {brief.run_notes.postings_analysed} postings analysed · "
                        f"hiring outlook: {outlook}")

    def render(self) -> str:
        out = [f"# Run transcript: \"{self.request}\"", ""]
        out.append(f"- Started: {self.started:%Y-%m-%d %H:%M} UTC" + (f" · thread `{self.thread_id}`" if self.thread_id else ""))
        if self.outcome:
            out.append(f"- Result: {self.outcome}")
        if line := self.usage_line():
            out.append(f"- {line}")
        out += ["", "## Questions the agent asked", ""]
        if self.rounds:
            for lines in self.rounds:
                out += [*lines, ""]
        else:
            out += ["None - the request was specific enough to search straight away.", ""]
        if self.reviews:
            out += ["## Plan review", "", *self.reviews, ""]
        out += ["## Progress log", "", *(self.log or ["(no events)"]), ""]
        return "\n".join(out)

    def save(self, path: Path) -> None:
        path.write_text(self.render(), encoding="utf-8")


def _answer_for(answer: Any, index: int, field: str) -> str:
    """Mirror of nodes.intake.pair_answers for display purposes."""
    if isinstance(answer, dict):
        value = answer.get(str(index), answer.get(index, answer.get(field)))
        return str(value).strip() if value not in (None, "") else ""
    if isinstance(answer, list | tuple):
        return str(answer[index]).strip() if index < len(answer) else ""
    return str(answer or "").strip() if index == 0 else ""
