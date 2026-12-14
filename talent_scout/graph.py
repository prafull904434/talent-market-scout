"""The Talent Market Scout graph - wiring only; node logic lives in talent_scout/nodes/.

    START -> intake ─┬─ questions pending ──> clarify ──(interrupt / resume)──> intake
                     ├─ clear ──────────────> plan_search ─┬─ review on ─> review_plan ─┬─ approve/edit ─> gather
                     │                                     │   (interrupt / resume)      └─ revise ───────> plan_search
                     │                                     └─ review off ──────────────────────────────────> gather
                     └─ cannot proceed ─────> write_brief
    gather <──> tools                       (model decides the searches; search_jobs is a bound @tool)
    gather ──> collect ──Send x N──> analyse_batch ──> assess_coverage      (parallel tagging)
    assess_coverage ─┬─ too few & retries left ──> broaden ──> gather       (at most 2 retries)
                     └─ enough / retries used ───> compute_facts ──> write_brief ──> END

Routing decisions are plain functions of state so they are easy to test and to read.
"""

from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime

from .deps import Deps, build_deps
from .nodes.analysis import analyse_batch, compute_facts, route_to_analysis
from .nodes.briefing import write_brief
from .nodes.gathering import (
    assess_coverage,
    broaden,
    collect,
    gather,
    route_after_assess,
    route_after_gather,
)
from .nodes.intake import clarify, intake
from .nodes.planning import plan_search, review_plan
from .schemas import ADZUNA_COUNTRIES
from .state import RunOptions, ScoutState
from .tools import make_search_tool

# ── Routing decisions ─────────────────────────────────────────────────────────


def route_after_intake(state: ScoutState) -> str:
    """Decision 1 - request clear? Pause to ask, search, or stop if a blocker remains unresolved."""
    if state.get("pending_questions"):
        return "clarify"
    request = state["request"]
    if not request.role or request.country_code not in ADZUNA_COUNTRIES:
        return "cannot_proceed"
    return "plan"


def route_after_plan(state: ScoutState, runtime: Runtime[RunOptions]) -> str:
    return "review_plan" if runtime.context.review_plan else "gather"


def route_after_review(state: ScoutState) -> str:
    return "plan_search" if state.get("plan_status") == "revise" else "gather"


# ── Graph ───────────────────────────────────────────────────────────────────────


def build_graph(deps: Deps | None = None, *, checkpointer=None, store=None):
    deps = deps or build_deps()
    search_tool = make_search_tool(deps)

    graph = StateGraph(ScoutState, context_schema=RunOptions)
    graph.add_node("intake", partial(intake, deps=deps))
    graph.add_node("clarify", partial(clarify, deps=deps))
    graph.add_node("plan_search", partial(plan_search, deps=deps))
    graph.add_node("review_plan", partial(review_plan, deps=deps))
    graph.add_node("gather", partial(gather, deps=deps, tool=search_tool))
    graph.add_node("tools", ToolNode([search_tool]))
    graph.add_node("collect", partial(collect, deps=deps))
    graph.add_node("analyse_batch", partial(analyse_batch, deps=deps))
    graph.add_node("assess_coverage", partial(assess_coverage, deps=deps))
    graph.add_node("broaden", partial(broaden, deps=deps))
    graph.add_node("compute_facts", partial(compute_facts, deps=deps))
    graph.add_node("write_brief", partial(write_brief, deps=deps))

    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake", route_after_intake,
        {"clarify": "clarify", "plan": "plan_search", "cannot_proceed": "write_brief"},
    )
    graph.add_edge("clarify", "intake")
    graph.add_conditional_edges("plan_search", route_after_plan, ["review_plan", "gather"])
    graph.add_conditional_edges("review_plan", route_after_review, ["plan_search", "gather"])
    graph.add_conditional_edges("gather", route_after_gather, ["tools", "collect"])
    graph.add_edge("tools", "gather")
    graph.add_conditional_edges("collect", partial(route_to_analysis, deps=deps), ["analyse_batch", "assess_coverage"])
    graph.add_edge("analyse_batch", "assess_coverage")
    graph.add_conditional_edges(
        "assess_coverage", partial(route_after_assess, deps=deps),
        {"broaden": "broaden", "enough": "compute_facts"},
    )
    graph.add_edge("broaden", "gather")
    graph.add_edge("compute_facts", "write_brief")
    graph.add_edge("write_brief", END)
    return graph.compile(checkpointer=checkpointer, store=store)
