"""Graph state, reducers and per-run options.

`ScoutState` is the single typed record every node reads from and writes to.
Fields with an `Annotated[..., reducer]` type are *accumulated* across node
updates (and across the parallel Send branches); every other field is simply
overwritten by the last node that writes it.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import add_messages

from .schemas import (
    CHECKPOINT_MODELS,
    QA,
    BroadenStep,
    ClarifyingQuestion,
    CoverageCheck,
    DedupeReport,
    FactSheet,
    HiringRequest,
    MarketBrief,
    Posting,
    PostingExtraction,
    RunNote,
    SearchCall,
    SearchPlan,
)


def merge_dicts(left: dict | None, right: dict | None) -> dict:
    """Reducer: union of dicts keyed by posting id; parallel branches write disjoint keys."""
    return {**(left or {}), **(right or {})}


class ScoutState(TypedDict, total=False):
    # ── Input ──────────────────────────────────────────────────────────────
    raw_request: str  # the hiring request as typed, e.g. "Engineer, Texas"
    form_details: dict[str, str]  # optional structured fields (seniority / work_mode / currency)
    run_options: dict[str, Any]  # how the run was started (user, plan review), reused when it is resumed

    # ── Intake & clarification (pause #1) ─────────────────────────────────
    request: HiringRequest  # current interpretation; re-derived after every answer
    pending_questions: list[ClarifyingQuestion]  # non-empty => route to the clarify pause
    clarifications: Annotated[list[QA], operator.add]  # every question asked + answer given
    clarify_rounds: int  # pauses used so far (capped by settings.max_clarify_rounds)

    # ── Planning (optional pause #2) ──────────────────────────────────────
    plan: SearchPlan  # what to fetch; edited by the user or by broaden
    plan_status: Literal["draft", "approved", "revise"]
    plan_feedback: str | None  # free-text change request from the plan review
    plan_revisions: int
    plan_review_log: Annotated[list[str], operator.add]

    # ── Gathering loop (LLM <-> search tool) ─────────────────────────────
    messages: Annotated[list[AnyMessage], add_messages]  # tool-calling transcript, reset each round
    allowed_tool_calls: list[str]  # tool-call ids inside this round's search budget
    gather_turns: int  # LLM turns in the current round
    fetch_round: int  # 0 = first fetch, 1-2 = broadening retries
    postings: Annotated[dict[str, Posting], merge_dicts]  # every advert fetched, keyed by Adzuna id
    search_log: Annotated[list[SearchCall], operator.add]  # audit trail of every API call
    broaden_log: Annotated[list[BroadenStep], operator.add]

    # ── Per-posting analysis (parallel Send batches) ──────────────────────
    candidate_ids: list[str]  # deduped + pre-filtered ids, in analysis order
    dedupe: DedupeReport
    extractions: Annotated[dict[str, PostingExtraction], merge_dicts]  # LLM tags per posting id
    coverage: Annotated[list[CoverageCheck], operator.add]  # each "enough postings?" decision

    # ── Output ────────────────────────────────────────────────────────────
    facts: FactSheet  # deterministic statistics + citable facts
    brief: MarketBrief
    brief_markdown: str
    notes: Annotated[list[RunNote], operator.add]  # warnings/assumptions raised along the way
    status: Literal["running", "done", "stopped"]


class BatchInput(TypedDict):
    """Private input of one `analyse_batch` branch, sent via the Send API."""

    postings: list[Posting]
    batch_no: int
    batch_total: int
    role: str
    seniority: str | None
    fetch_round: int


@dataclass
class RunOptions:
    """Per-invocation options (LangGraph runtime context, not checkpointed)."""

    user_id: str = "default"
    review_plan: bool = False  # enable pause #2: approve/edit the search plan before fetching


def make_serializer() -> JsonPlusSerializer:
    """Checkpoint serializer that explicitly allows our Pydantic state models.

    LangGraph warns about (and will soon block) deserialising unregistered
    classes from checkpoints; registering them keeps resume safe and quiet.
    """
    allowed = [(model.__module__, model.__name__) for model in CHECKPOINT_MODELS]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)


def state_value(state: dict[str, Any], key: str, default: Any = None) -> Any:
    value = state.get(key)
    return default if value is None else value
