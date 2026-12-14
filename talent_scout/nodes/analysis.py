"""Per-posting analysis (parallel Send batches) and deterministic statistics.

`route_to_analysis` is the conditional edge out of `collect`: it splits every
not-yet-tagged candidate into batches of `batch_size` and fans them out with the
Send API, so 400 postings become 16 parallel LLM calls that each fit easily in
context. Each `analyse_batch` branch returns its tags keyed by posting id; the
`extractions` reducer merges the branches. Postings are tagged once, even when
later broadening rounds add more.
"""

from __future__ import annotations

import re

from langgraph.runtime import Runtime
from langgraph.types import Send

from ..analytics.facts import build_fact_sheet
from ..analytics.skills import lexicon_skills
from ..deps import Deps
from ..llm import StructuredOutputError, structured_call
from ..progress import emit
from ..prompts import extract_messages
from ..schemas import BatchTags, DedupeReport, Posting, PostingExtraction, RunNote
from ..state import BatchInput, RunOptions, ScoutState

_SCOPE_RANK = {"city": 0, "region": 1, "country": 2}


def route_to_analysis(state: ScoutState, *, deps: Deps) -> list[Send] | str:
    extractions = state.get("extractions") or {}
    postings = state.get("postings") or {}
    todo = [postings[i] for i in state.get("candidate_ids") or [] if i not in extractions]
    if not todo:
        return "assess_coverage"
    size = deps.settings.batch_size
    batches = [todo[i : i + size] for i in range(0, len(todo), size)]
    request = state["request"]
    emit("analyse", f"Tagging {len(todo)} postings in {len(batches)} parallel batch(es)")
    return [
        Send("analyse_batch", BatchInput(
            postings=batch, batch_no=n, batch_total=len(batches), role=request.role or "",
            seniority=request.seniority, fetch_round=state.get("fetch_round", 0),
        ))
        for n, batch in enumerate(batches, 1)
    ]


def analyse_batch(batch: BatchInput, *, deps: Deps) -> dict:
    postings = batch["postings"]
    ids = [p.id for p in postings]

    def validate(out: BatchTags) -> list[str]:
        returned = {t.posting_id for t in out.postings}
        missing = [i for i in ids if i not in returned]
        unknown = sorted(returned - set(ids))
        problems = []
        if len(missing) > max(1, len(ids) // 10):  # a few gaps are back-filled by the lexicon instead
            problems.append(f"missing entries for ids {missing[:15]}")
        if unknown:
            problems.append(f"unknown ids {unknown[:15]} - copy ids exactly as given")
        return problems

    notes: list[RunNote] = []
    tags: dict[str, PostingExtraction] = {}
    try:
        out = structured_call(
            deps.llm, "extract", BatchTags, extract_messages(batch["role"], batch["seniority"], postings),
            validate=validate, label=f"tagging batch {batch['batch_no']}",
        )
    except StructuredOutputError as exc:
        out = exc.last_parsed
        notes.append(RunNote(kind="warning", source="analyse_batch",
                             text=f"Batch {batch['batch_no']}: model tagging failed validation; "
                                  "untagged postings were tagged by the keyword lexicon."))
    if out is not None:
        for t in out.postings:
            if t.posting_id in ids and t.posting_id not in tags:
                tags[t.posting_id] = PostingExtraction(**t.model_dump(), source="llm")
    for posting in postings:
        if posting.id not in tags:
            tags[posting.id] = lexicon_extraction(posting)
    emit("analyse", f"Batch {batch['batch_no']}/{batch['batch_total']}: "
                    f"{sum(t.relevant for t in tags.values())}/{len(postings)} relevant")
    return {"extractions": tags, "notes": notes}


_LEVELS = [
    ("intern", r"\b(intern|internship|trainee)\b"),
    ("lead", r"\b(lead|principal|head|manager|director)\b"),
    ("senior", r"\b(senior|sr\.?|staff)\b"),
    ("junior", r"\b(junior|jr\.?|graduate|entry[- ]level|associate)\b"),
]


def lexicon_extraction(posting: Posting) -> PostingExtraction:
    """Degraded-mode tags: keyword rules instead of the model (relevance = passed the title pre-filter)."""
    text = f"{posting.title} {posting.description}"
    title = posting.title.lower()
    seniority = next((level for level, pattern in _LEVELS if re.search(pattern, title)), "unknown")
    lowered = text.lower()
    mode = ("remote" if re.search(r"\bremote\b|work from home|\bwfh\b", lowered)
            else "hybrid" if "hybrid" in lowered
            else "onsite" if re.search(r"\bon[- ]?site\b|in[- ]office", lowered) else "unknown")
    return PostingExtraction(
        posting_id=posting.id, relevant=True, seniority=seniority, work_mode=mode,
        skills=lexicon_skills(text), pay_period="unknown", source="lexicon_fallback",
    )


def compute_facts(state: ScoutState, runtime: Runtime[RunOptions], *, deps: Deps) -> dict:
    request, plan = state["request"], state["plan"]
    extractions = state.get("extractions") or {}
    postings = state.get("postings") or {}
    candidates = state.get("candidate_ids") or []
    relevant = [postings[i] for i in candidates if (t := extractions.get(i)) and t.relevant]
    judged_irrelevant = sum(1 for i in candidates if (t := extractions.get(i)) and not t.relevant)
    widened = _SCOPE_RANK.get(plan.location_scope, 2) > _SCOPE_RANK.get(request.location_scope or "country", 2)
    sheet = build_fact_sheet(
        request=request, plan=plan, relevant=relevant, extractions=extractions,
        search_log=state.get("search_log") or [], dedupe_report=state.get("dedupe") or DedupeReport(),
        judged_irrelevant=judged_irrelevant, fx=deps.fx, now=deps.clock(), location_widened=widened,
    ) if relevant else None
    emit("facts", f"Computed {len(sheet.facts)} facts from {len(relevant)} postings" if sheet
         else "No relevant postings to analyse")
    return {"facts": sheet}
