"""The fetch loop: gather <-> tools, collect, the "enough postings?" decision, broaden.

    gather ──tool calls──> tools ──> gather ... ──no tool calls──> collect
    collect ──Send──> analyse_batch (parallel) ──> assess_coverage
    assess_coverage ──too few──> broaden ──> gather        (at most 2 retries)
                    └─enough / retries used─> compute_facts

Division of labour: the model decides *how* to search (phrasing, pagination,
location spellings) through tool calls; code owns the budget and the
broadening ladder (geography and date window), because those change what the
brief is allowed to claim.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime

from ..analytics.postings import dedupe, passes_prefilter
from ..deps import Deps
from ..llm import raise_if_fatal
from ..progress import emit
from ..prompts import GATHER_SYSTEM, gather_instruction
from ..schemas import BroadenStep, CoverageCheck, DedupeReport, RunNote, SearchPlan
from ..state import RunOptions, ScoutState

# --------------------------------------------------------------------------- gather (LLM with tools)


def relevant_count(state: ScoutState) -> int:
    extractions = state.get("extractions") or {}
    return sum(1 for i in state.get("candidate_ids") or [] if (t := extractions.get(i)) and t.relevant)


def gather(state: ScoutState, runtime: Runtime[RunOptions], *, deps: Deps, tool: BaseTool) -> dict:
    settings = deps.settings
    plan: SearchPlan = state["plan"]
    fetch_round = state.get("fetch_round", 0)
    messages = state.get("messages") or []
    turns = state.get("gather_turns", 0)
    round_calls = [c for c in state.get("search_log") or [] if c.fetch_round == fetch_round]
    remaining = settings.max_searches_per_round - len(round_calls)

    new_messages = []
    if not messages:  # first turn of this fetch round
        new_messages.append(HumanMessage(gather_instruction(
            plan, fetch_round, settings.max_broaden_retries + 1, settings.max_searches_per_round,
            relevant_count(state), [c for step in state.get("broaden_log") or [] for c in step.changes],
            state.get("search_log") or [],
        )))
        emit("gather", f"Fetch round {fetch_round + 1}: {plan.describe()}")

    if remaining <= 0 or turns >= settings.max_gather_turns:
        stop = AIMessage("Search budget for this round is used up.")
        return {"messages": [*new_messages, stop], "allowed_tool_calls": [], "gather_turns": turns + 1}
    if _ran_planned_searches(messages):
        # Code took over this round. Its tool calls were not written by the model (no thinking block), so
        # they are not replayed to it; the round ends and the coverage check decides what happens next.
        return {"messages": [AIMessage("Planned searches completed.")], "allowed_tool_calls": [],
                "gather_turns": turns + 1}

    notes: list[RunNote] = []
    model = deps.llm.for_purpose("gather")
    try:
        response = model.bind_tools([tool]).invoke([SystemMessage(GATHER_SYSTEM), *messages, *new_messages])
    except Exception as exc:  # model unavailable -> run the planned searches without it
        raise_if_fatal(exc, model)
        response = planned_searches(plan, round_calls, fetch_round) or AIMessage("Model unavailable; stopping.")
        notes.append(RunNote(kind="warning", source="gather",
                             text=f"Search operator model failed ({type(exc).__name__}); ran the planned searches directly."))

    if not round_calls and not getattr(response, "tool_calls", None):
        # The model ended the round without searching at all - never let that waste a round.
        forced = planned_searches(plan, round_calls, fetch_round)
        if forced is not None:
            response = forced
            notes.append(RunNote(kind="warning", source="gather",
                                 text="Search operator made no searches; ran the planned searches directly."))

    allowed = [call["id"] for call in (response.tool_calls or [])[: max(remaining, 0)]]
    return {"messages": [*new_messages, response], "allowed_tool_calls": allowed,
            "gather_turns": turns + 1, "notes": notes}


def _ran_planned_searches(messages: list) -> bool:
    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    return bool(last_ai and any(str(c.get("id", "")).startswith(PLANNED_PREFIX) for c in last_ai.tool_calls or []))


PLANNED_PREFIX = "planned-"


def planned_searches(plan: SearchPlan, round_calls: list, fetch_round: int) -> AIMessage | None:
    """Deterministic tool calls for every planned title variant not yet searched this round."""
    done = {c.title.lower() for c in round_calls if c.page == 1}
    calls = [
        {"name": "search_jobs", "args": {"title": title, "full_text": plan.full_text},
         "id": f"{PLANNED_PREFIX}{fetch_round}-{i}", "type": "tool_call"}
        for i, title in enumerate(plan.title_variants)
        if title.lower() not in done
    ]
    return AIMessage(content="", tool_calls=calls) if calls else None


def route_after_gather(state: ScoutState) -> str:
    last = (state.get("messages") or [None])[-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "collect"


# --------------------------------------------------------------------------- collect (dedupe + pre-filter)


def collect(state: ScoutState, runtime: Runtime[RunOptions], *, deps: Deps) -> dict:
    plan: SearchPlan = state["plan"]
    fetched = list((state.get("postings") or {}).values())
    unique, near_duplicates = dedupe(fetched)
    kept = [p for p in unique if passes_prefilter(p, plan)]
    rejected = len(unique) - len(kept)
    cap = deps.settings.max_postings_analysed
    capped = max(0, len(kept) - cap)
    kept = kept[:cap]  # unique is newest-first, so the cap keeps the freshest postings
    report = DedupeReport(fetched=len(fetched), near_duplicates=near_duplicates,
                          prefilter_rejected=rejected, capped=capped, candidates=len(kept))
    emit("collect", f"{len(fetched)} ads fetched -> {len(unique)} after removing near-duplicates -> "
                    f"{len(kept)} pass the title pre-filter" + (f" ({capped} over the cap dropped)" if capped else ""))
    return {"candidate_ids": [p.id for p in kept], "dedupe": report}


# --------------------------------------------------------------------------- enough postings?


def assess_coverage(state: ScoutState, runtime: Runtime[RunOptions], *, deps: Deps) -> dict:
    candidates = state.get("candidate_ids") or []
    extractions = state.get("extractions") or {}
    fetch_round = state.get("fetch_round", 0)
    round_calls = [c for c in state.get("search_log") or [] if c.fetch_round == fetch_round]
    relevant = relevant_count(state)
    check = CoverageCheck(
        fetch_round=fetch_round,
        candidates=len(candidates),
        analysed=sum(1 for i in candidates if i in extractions),
        relevant=relevant,
        threshold=deps.settings.min_relevant_postings,
        enough=relevant >= deps.settings.min_relevant_postings,
        searches_made=len(round_calls),
        searches_failed=sum(1 for c in round_calls if c.error),
    )
    emit("assess", f"{relevant} relevant postings confirmed (need {check.threshold})"
                   + ("" if check.enough else " - not enough"))
    return {"coverage": [check]}


def route_after_assess(state: ScoutState, *, deps: Deps) -> str:
    check = (state.get("coverage") or [None])[-1]
    if check is None or check.enough:
        return "enough"
    if state.get("fetch_round", 0) >= deps.settings.max_broaden_retries:
        return "enough"  # retries used up: continue with what we have; the brief says so
    if any(c.error and "credentials" in c.error for c in state.get("search_log") or []):
        return "enough"  # broadening cannot fix bad credentials
    return "broaden"


# --------------------------------------------------------------------------- broaden


def broaden(state: ScoutState, runtime: Runtime[RunOptions], *, deps: Deps) -> dict:
    """Deterministic broadening ladder. Level 1: wider net in the same place. Level 2: wider place."""
    plan: SearchPlan = state["plan"]
    request = state["request"]
    level = plan.broaden_level + 1
    updates: dict = {"broaden_level": level}
    changes: list[str] = []
    if level == 1:
        if not plan.full_text:
            updates["full_text"] = True
            changes.append("matched ad descriptions as well as titles")
        if plan.max_days_old < 60:
            updates["max_days_old"] = 60
            changes.append(f"extended the window from {plan.max_days_old} to 60 days")
        if plan.location_scope == "city" and (plan.distance_km or 0) < 50:
            updates["distance_km"] = 50
            changes.append(f"widened the radius to 50 km around {plan.location}")
    else:
        if plan.location_scope == "city" and request.broader_location:
            updates.update(location=request.broader_location, location_scope="region", distance_km=None,
                           location_aliases=[])
            changes.append(f"widened the location from {plan.location} to {request.broader_location}")
        elif plan.location_scope in ("city", "region"):
            updates.update(location=None, location_scope="country", distance_km=None, location_aliases=[])
            changes.append(f"widened the location from {plan.location} to all of {request.country_name}")
        if plan.max_days_old < 90:
            updates["max_days_old"] = 90
            changes.append("extended the window to 90 days")
        if not plan.full_text:
            updates["full_text"] = True
            changes.append("matched ad descriptions as well as titles")
    if not changes:
        changes.append("no structural change left; asked the search operator for new title phrasings")
    emit("broaden", f"Too few postings - broadening (retry {level} of {deps.settings.max_broaden_retries}): "
                    + "; ".join(changes))
    return {
        "plan": plan.model_copy(update=updates),
        "fetch_round": state.get("fetch_round", 0) + 1,
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],  # fresh tool transcript for the new round
        "gather_turns": 0,
        "allowed_tool_calls": [],
        "broaden_log": [BroadenStep(level=level, changes=changes)],
    }
