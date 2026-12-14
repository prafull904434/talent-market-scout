"""Search planning and the optional plan review - human-in-the-loop pause #2.

`plan_search` asks the model for title variants and filter keywords; code owns
the guard-rails (location comes from the resolved request, numbers are clamped).
When the run is started with `review_plan=True`, `review_plan` pauses so the
user can approve the plan, edit it directly, or send it back with feedback.
"""

from __future__ import annotations

import re
from typing import Any

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from ..config import Settings
from ..deps import Deps
from ..llm import StructuredOutputError, structured_call
from ..progress import emit
from ..prompts import plan_messages
from ..schemas import HiringRequest, PlanDraft, RunNote, SearchPlan
from ..state import RunOptions, ScoutState

_STOPWORDS = {"and", "or", "of", "the", "for", "in", "a", "an", "&", "-", "/"}


def plan_search(state: ScoutState, runtime: Runtime[RunOptions], *, deps: Deps) -> dict:
    request = state["request"]
    revising = state.get("plan_status") == "revise"
    feedback = state.get("plan_feedback") if revising else None
    notes: list[RunNote] = []
    try:
        draft = structured_call(
            deps.llm, "plan", PlanDraft, plan_messages(request, feedback, state.get("plan")),
            validate=lambda d: [] if d.title_variants else ["title_variants is empty"],
            label="planning",
        )
    except StructuredOutputError as exc:
        draft = default_draft(request)
        notes.append(RunNote(kind="warning", source="plan_search",
                             text=f"Search plan built from the role name only because the model failed ({exc})."))
    plan = to_plan(request, draft, deps.settings)
    emit("plan", plan.describe())
    return {"plan": plan, "plan_status": "draft", "plan_feedback": None, "notes": notes}


def default_draft(request: HiringRequest) -> PlanDraft:
    role = request.role or "job"
    return PlanDraft(
        title_variants=[role], relevance_keywords=_keywords_from_titles([role]), exclude_keywords=[],
        distance_km=30, max_days_old=30, target_postings=150, rationale="Fallback plan: the role name as given.",
    )


def to_plan(request: HiringRequest, draft: PlanDraft, settings: Settings) -> SearchPlan:
    """Apply guard-rails: the request owns geography; numbers are clamped to sane ranges."""
    variants = list(draft.title_variants)
    if request.role and request.role.lower() not in {v.lower() for v in variants}:
        variants = [request.role, *variants][:4]
    keywords = draft.relevance_keywords or _keywords_from_titles(variants)
    scope = request.location_scope or "country"
    city = scope == "city" and bool(request.location)
    return SearchPlan(
        country_code=request.country_code or "us",
        title_variants=variants,
        relevance_keywords=keywords,
        exclude_keywords=draft.exclude_keywords,
        location=request.location if scope != "country" else None,
        location_aliases=[a for a in draft.location_aliases if a.lower() != (request.location or "").lower()]
        if scope != "country" and request.location else [],
        location_scope=scope,
        distance_km=_clamp(draft.distance_km or 30, 5, 100) if city else None,
        max_days_old=_clamp(draft.max_days_old, 7, 90),
        target_postings=_clamp(draft.target_postings, 50, settings.max_postings_analysed),
        rationale=draft.rationale,
    )


def _keywords_from_titles(titles: list[str]) -> list[str]:
    words = []
    for title in titles:
        words += [w for w in re.findall(r"[a-z0-9+#]+", title.lower()) if w not in _STOPWORDS and len(w) > 1]
    return list(dict.fromkeys(words))


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


# --------------------------------------------------------------------------- review (pause)


def review_plan(state: ScoutState, runtime: Runtime[RunOptions], *, deps: Deps) -> dict:
    plan = state["plan"]
    revisions = state.get("plan_revisions", 0)
    can_revise = revisions < deps.settings.max_plan_revisions
    decision = interrupt({
        "kind": "review_plan",
        "plan": plan.model_dump(mode="json"),
        "summary": plan.describe(),
        "can_revise": can_revise,
    })
    action, payload = parse_decision(decision)

    if action == "edit":
        edited, changes = apply_edits(plan, payload, deps.settings)
        emit("review", "Plan edited: " + ("; ".join(changes) or "no effective change"))
        return {"plan": edited, "plan_status": "approved",
                "plan_review_log": [f"Edited by the user: {'; '.join(changes) or 'no effective change'}"]}
    if action == "revise" and can_revise:
        emit("review", f"Re-planning with feedback: {payload}")
        return {"plan_status": "revise", "plan_feedback": str(payload), "plan_revisions": revisions + 1,
                "plan_review_log": [f"Sent back for re-planning: \"{payload}\""]}
    note = "Approved as proposed" if action == "approve" else f"Approved after the revision limit (feedback: \"{payload}\")"
    emit("review", note)
    return {"plan_status": "approved", "plan_review_log": [f"{note}: {plan.describe()}"]}


def parse_decision(decision: Any) -> tuple[str, Any]:
    """'approve' | {'action': 'approve'} | {'action': 'edit', 'plan': {...}} | {'action': 'revise', 'feedback': '...'} | free text."""
    if isinstance(decision, dict):
        action = str(decision.get("action", "approve")).lower()
        if action == "edit":
            return "edit", decision.get("plan") or {}
        if action == "revise":
            return "revise", decision.get("feedback") or ""
        return "approve", None
    text = str(decision or "").strip()
    if text.lower() in {"", "y", "yes", "ok", "okay", "approve", "approved", "go", "looks good", "lgtm"}:
        return "approve", None
    return "revise", text


def apply_edits(plan: SearchPlan, edits: dict[str, Any], settings: Settings) -> tuple[SearchPlan, list[str]]:
    allowed = {"title_variants", "relevance_keywords", "exclude_keywords", "location", "location_scope",
               "distance_km", "max_days_old", "target_postings"}
    updates: dict[str, Any] = {}
    for key, value in edits.items():
        if key not in allowed:
            continue
        if key in {"title_variants", "relevance_keywords", "exclude_keywords"}:
            items = value.split(",") if isinstance(value, str) else list(value or [])
            value = [str(v).strip() for v in items if str(v).strip()]
            if key != "title_variants":
                value = [v.lower() for v in value]
            if key == "title_variants" and not value:
                continue
        elif key in {"distance_km", "max_days_old", "target_postings"}:
            if value in (None, ""):
                continue
            bounds = {"distance_km": (5, 100), "max_days_old": (7, 90),
                      "target_postings": (50, settings.max_postings_analysed)}[key]
            value = _clamp(value, *bounds)
        elif key == "location":
            value = str(value).strip() or None
        elif key == "location_scope" and value not in ("city", "region", "country"):
            continue
        if getattr(plan, key) != value:
            updates[key] = value
    location = updates.get("location", plan.location)
    if location != plan.location:
        updates["location_aliases"] = []  # the spellings belonged to the old place
    scope = "country" if location is None else updates.get("location_scope", plan.location_scope)
    if scope != plan.location_scope:
        updates["location_scope"] = scope
    if scope != "city":
        updates["distance_km"] = None
    elif updates.get("distance_km", plan.distance_km) is None:
        updates["distance_km"] = 30
    updates = {k: v for k, v in updates.items() if getattr(plan, k) != v}
    changes = [f"{k}: {getattr(plan, k)} -> {v}" for k, v in updates.items()]
    return plan.model_copy(update=updates), changes
