"""The jobs API as a LangChain tool, bound to the search-operator model.

The model chooses *what* to search (title phrasing, page, location spelling);
the plan in state fixes the guard-rails it cannot change (country, date window,
radius). Each call returns a `Command` that writes the fetched postings and an
audit record straight into graph state, plus a short summary message that the
model reads to decide its next move. Full postings never enter the model's
context, which keeps the tool loop cheap.
"""

from __future__ import annotations

from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from .adzuna import AdzunaAuthError, AdzunaBadRequestError, AdzunaError
from .analytics.postings import passes_prefilter
from .deps import Deps
from .progress import emit
from .schemas import Posting, SearchCall, SearchPlan

BUDGET_EXHAUSTED = "Not executed: this round's search budget is used up. Stop searching and summarise."


def make_search_tool(deps: Deps) -> BaseTool:
    client = deps.adzuna

    @tool("search_jobs", parse_docstring=True)
    def search_jobs(
        title: str,
        page: int = 1,
        location: str | None = None,
        full_text: bool = False,
        *,
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        """Search the Adzuna job board and add new adverts to the collection.

        Args:
            title: Job-title keywords, e.g. "data analyst". Matched against ad titles, or titles and descriptions when full_text is true.
            page: Results page (50 ads per page, newest first). Use 2, 3, ... only after a full and mostly relevant previous page.
            location: One of the plan's other spellings of its location, e.g. "Bengaluru" for "Bangalore". Omit to use the plan's location.
            full_text: Also match ad descriptions. Broader but noisier; only honoured once the search has been broadened.
        """
        if tool_call_id not in (state.get("allowed_tool_calls") or []):
            return Command(update={"messages": [ToolMessage(BUDGET_EXHAUSTED, tool_call_id=tool_call_id, status="error")]})

        plan: SearchPlan = state["plan"]
        fetch_round = state.get("fetch_round", 0)
        notes = []
        if full_text and not plan.full_text:
            full_text = False
            notes.append("full-text matching is not enabled until the search is broadened; searched titles only")
        page = min(max(page, 1), 10)
        if location and not _same_place(location, plan):
            notes.append(f"location '{location}' is not the plan's location or one of its spellings; "
                         f"searched {plan.location or 'the whole country'} instead")
            location = None
        where = (location or plan.location or "").strip() or None
        distance = plan.distance_km if (where and plan.location_scope == "city") else None
        call = SearchCall(
            fetch_round=fetch_round, title=title, location=where, page=page, full_text=full_text,
            max_days_old=plan.max_days_old, distance_km=distance,
        )
        try:
            result = client.search(
                plan.country_code,
                page=page,
                title_only=None if full_text else title,
                what=title if full_text else None,
                where=where,
                distance=distance,
                max_days_old=plan.max_days_old,
            )
        except AdzunaError as exc:
            call.error = str(exc)
            emit("search", f"✗ '{title}' in {where or 'whole country'} p{page}: {exc}")
            advice = (
                "Stop searching: credentials are invalid." if isinstance(exc, AdzunaAuthError)
                else "Try a different location spelling or title." if isinstance(exc, AdzunaBadRequestError)
                else "The service is struggling; make at most one more attempt."
            )
            return Command(update={
                "search_log": [call],
                "messages": [ToolMessage(f"Search failed: {exc} {advice}", tool_call_id=tool_call_id, status="error")],
            })

        parsed = [Posting.from_adzuna(raw, query=title, fetch_round=fetch_round) for raw in result.results]
        postings = [p for p in parsed if p is not None]
        existing = state.get("postings") or {}
        new = {p.id: p for p in postings if p.id not in existing}
        relevant_titles = sum(1 for p in postings if passes_prefilter(p, plan))
        call.returned, call.new_unique, call.market_total, call.cached = len(postings), len(new), result.count, result.cached

        samples = " | ".join(dict.fromkeys(p.title for p in postings[:8]))
        summary = (
            f"'{title}' in {where or 'whole country'} (page {page}, last {plan.max_days_old} days, "
            f"{'titles+descriptions' if full_text else 'titles only'}): {len(postings)} ads returned"
            f"{'' if result.count is None else f' of {result.count:,} matching on Adzuna'}; "
            f"{len(new)} new; {relevant_titles}/{len(postings)} titles pass the relevance pre-filter. "
            f"Collected so far: {len(existing) + len(new)} unique ads (target {plan.target_postings} relevant)."
            + (f"\nSample titles: {samples}" if samples else "")
            + (f"\nNote: {'; '.join(notes)}" if notes else "")
        )
        emit("search", f"'{title}' in {where or 'whole country'} p{page}: {len(postings)} ads, {len(new)} new"
             + (" (cached)" if result.cached else ""))
        return Command(update={
            "postings": new,
            "search_log": [call],
            "messages": [ToolMessage(summary, tool_call_id=tool_call_id)],
        })

    return search_jobs


def _place_key(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _same_place(location: str, plan: SearchPlan) -> bool:
    """Geography is decided by the request, the plan review and broadening - not by the search model."""
    if not plan.location:
        return False
    return _place_key(location) in {_place_key(p) for p in [plan.location, *plan.location_aliases]}
