"""Command-line interface.

    python -m talent_scout "Data Analyst, Bangalore"
    python -m talent_scout "Engineer, Texas" --review-plan
    python -m talent_scout "Engineer, Texas" --answers '[["Software engineer", "Austin"]]'
    python -m talent_scout --resume <thread_id>        # continue a paused run (state is in SQLite)

Pauses are answered interactively, or from --answers: a JSON list consumed in order,
one entry per pause (a list of answers for a clarification, "approve" / free-text
feedback / {"action": "edit", "plan": {...}} for a plan review).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT, Settings
from .deps import build_deps
from .llm import LLMConfigurationError
from .runner import Pause, RunResult, ScoutRunner
from .transcript import Transcript


def _print_event(event: dict[str, str]) -> None:
    print(f"  · [{event.get('stage', '')}] {event.get('text', '')}", flush=True)


def ask_clarification(pause: Pause) -> list[str]:
    payload = pause.payload
    print(f"\nThe agent needs to clarify (round {payload['round']} of {payload['max_rounds']}):")
    answers = []
    for i, q in enumerate(payload["questions"], 1):
        print(f"\n  Q{i}. {q['question']}")
        for j, option in enumerate(q.get("options") or [], 1):
            print(f"      {j}) {option}")
        raw = input("     > ").strip()
        options = q.get("options") or []
        answers.append(options[int(raw) - 1] if raw.isdigit() and 0 < int(raw) <= len(options) else raw)
    return answers


def ask_plan_review(pause: Pause) -> Any:
    plan = pause.payload["plan"]
    print("\nProposed search plan:")
    print(f"  {pause.payload['summary']}")
    if plan.get("rationale"):
        print(f"  Why: {plan['rationale']}")
    choice = input("\n  [Enter] approve · [e] edit fields · or type feedback to re-plan: ").strip()
    if choice.lower() != "e":
        return choice or "approve"
    edits: dict[str, Any] = {}
    for key, label in [("title_variants", "titles (comma-separated)"), ("location", "location (blank = whole country)"),
                       ("max_days_old", "max age in days"), ("target_postings", "target postings")]:
        current = plan.get(key)
        shown = ", ".join(current) if isinstance(current, list) else current
        value = input(f"    {label} [{shown}]: ").strip()
        if value:
            edits[key] = value
    return {"action": "edit", "plan": edits}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "run"


def write_outputs(result: RunResult, out_dir: Path, transcript: Transcript) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if result.brief:
        (out_dir / "brief.json").write_text(result.brief.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if result.markdown:
        (out_dir / "brief.md").write_text(result.markdown + "\n", encoding="utf-8")
    transcript.save(out_dir / "transcript.md")
    print(f"\nSaved: {out_dir}/brief.json, brief.md, transcript.md")


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scout", description="Talent Market Scout - evidence-backed hiring briefs")
    parser.add_argument("request", nargs="?", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--review-plan", action="store_true", help="pause to approve/edit the search plan")
    parser.add_argument("--user", help="user id for remembered preferences (default: 'default')")
    parser.add_argument("--seniority", choices=["intern", "junior", "mid", "senior", "lead"])
    parser.add_argument("--work-mode", choices=["remote", "hybrid", "onsite"])
    parser.add_argument("--currency", help="ISO currency for pay figures, e.g. USD (remembered for next runs)")
    parser.add_argument("--answers", help="JSON list of answers for the pauses, in order (non-interactive)")
    parser.add_argument("--resume", metavar="THREAD_ID", help="resume a paused run")
    parser.add_argument("--out", type=Path, help="output folder (default: outputs/<request>)")
    parser.add_argument("--quiet", action="store_true", help="hide progress events")
    args = parser.parse_args(argv)
    if not args.request and not args.resume:
        parser.error("give a request, or --resume THREAD_ID")

    settings = Settings.from_env()
    if problems := settings.problems():
        print("Configuration problem:\n  " + "\n  ".join(problems) + "\nSee .env.example.", file=sys.stderr)
        return 2

    scripted: list[Any] = json.loads(args.answers) if args.answers else []
    on_event = None if args.quiet else _print_event
    runner = ScoutRunner(build_deps(settings))
    form = {k: v for k, v in {"seniority": args.seniority, "work_mode": args.work_mode,
                              "currency": (args.currency or "").upper() or None}.items() if v}
    request = args.request or ""
    transcript = Transcript(request or f"(resumed thread {args.resume})", thread_id=args.resume)

    try:
        if args.resume:
            result = runner.result(args.resume)
            if result.status != "paused":
                print("That run is not paused.")
                return 1
        else:
            print(f"Talent Market Scout · {request}\nModel: {settings.model_summary()}")
            result = runner.start(request, form_details=form, user_id=args.user or "default",
                                  review_plan=args.review_plan, on_event=on_event)
        transcript.events(result)

        while result.status == "paused":
            pause = result.pause
            print(f"\n(paused - thread {result.thread_id}; resume later with --resume {result.thread_id})")
            if scripted:
                answer = scripted.pop(0)
                print(f"  scripted answer: {answer}")
            elif sys.stdin.isatty():
                answer = ask_clarification(pause) if pause.kind == "clarify" else ask_plan_review(pause)
            else:
                print("Paused for input and no --answers left; resume later with --resume.")
                return 3
            transcript.answered(pause, answer)
            # options not given on the command line are taken from how the run was started
            result = runner.resume(result.thread_id, answer, user_id=args.user,
                                   review_plan=True if args.review_plan else None, on_event=on_event)
            transcript.events(result)
    except LLMConfigurationError as exc:
        print(f"\nThe language model rejected the request: {exc}\nCheck your API key and SCOUT_MODEL.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        thread = transcript.thread_id
        hint = f" The run is saved: continue with --resume {thread}" if thread else ""
        print(f"\nStopped.{hint}", file=sys.stderr)
        return 130

    brief = result.brief
    if brief is None:
        print("The run ended without a brief.", file=sys.stderr)
        return 1
    outlook = brief.hiring_outlook
    print("\n" + "=" * 72)
    print(f"{brief.request.role} · {brief.request.location} — "
          f"{outlook.rating + ': ' + outlook.reason if outlook else brief.status}")
    print(brief.summary)
    transcript.finished(result)
    if line := transcript.usage_line():
        print(line.replace("`", ""))
    out_dir = args.out or PROJECT_ROOT / "outputs" / slug(request or args.resume)
    write_outputs(result, out_dir, transcript)
    return 0


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    sys.exit(run())


if __name__ == "__main__":
    main()
