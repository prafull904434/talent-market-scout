"""Talent Market Scout - minimal web UI.

    streamlit run app.py

The UI is a thin shell over `ScoutRunner`: it starts a run, renders whichever
pause the graph is waiting on (clarifying questions, or the optional plan
review), sends the answer back with Command(resume=...) on the same thread, and
shows the finished brief. Paused runs live in the SQLite checkpointer, so the
thread id in the URL (?thread=...) survives a page reload, and the same run can
be resumed from the CLI with `python -m talent_scout --resume <thread id>`.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from typing import Any

import streamlit as st

from talent_scout.analytics.salary import format_money
from talent_scout.config import Settings
from talent_scout.deps import build_deps
from talent_scout.llm import LLMConfigurationError
from talent_scout.runner import EventHandler, Pause, RunResult, ScoutRunner
from talent_scout.schemas import SUPPORTED_CURRENCIES, MarketBrief

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")

EXAMPLES = ["Data Analyst, Bangalore", "Engineer, Texas", "Nurse, Manchester"]


# --------------------------------------------------------------------------- setup


def export_secrets() -> None:
    """Streamlit Community Cloud passes keys as st.secrets; the agent reads the environment."""
    try:
        secrets = dict(st.secrets)
    except Exception:  # no secrets.toml: local run configured through .env
        return
    for key, value in secrets.items():
        if key.isupper() and isinstance(value, str | int | float):
            os.environ.setdefault(key, str(value))


@st.cache_resource(show_spinner=False)
def get_runner() -> ScoutRunner:
    """One runner per server process: the graph, SQLite checkpointer and preference store are shared."""
    return ScoutRunner(build_deps(Settings.from_env()))


def init_session() -> None:
    defaults = {"result": None, "log": [], "error": None, "request_text": ""}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    # A reload (new session) of a page whose URL carries a thread id picks the run back up.
    thread = st.query_params.get("thread")
    if thread and st.session_state.result is None:
        restored = get_runner().result(thread)
        if restored.status == "paused" or restored.brief is not None:
            st.session_state.result = restored
        else:
            del st.query_params["thread"]


def reset() -> None:
    st.session_state.result = None
    st.session_state.log = []
    st.session_state.error = None
    st.query_params.clear()


def md(text: str) -> str:
    """Streamlit renders $...$ as LaTeX; pay figures like $95k must stay literal."""
    return text.replace("$", "\\$")


def run_step(label: str, call: Callable[[EventHandler], RunResult]) -> None:
    """Run the graph until it pauses or finishes, streaming its progress events."""
    st.session_state.error = None
    with st.status(label, expanded=True) as box:

        def on_event(event: dict[str, str]) -> None:
            box.markdown(md(f"**{event.get('stage', '')}** · {event.get('text', '')}"))

        try:
            result = call(on_event)
        except LLMConfigurationError as exc:
            box.update(label="The language model rejected the request", state="error")
            st.session_state.error = f"{exc} - check the API key and SCOUT_MODEL."
        except Exception as exc:  # the graph degrades gracefully; this is a last-resort guard
            box.update(label="The run stopped unexpectedly", state="error")
            st.session_state.error = f"{type(exc).__name__}: {exc}"
        else:
            box.update(label="Paused - the agent needs your input" if result.status == "paused" else "Brief ready",
                       state="complete", expanded=False)
    if st.session_state.error:
        st.error(st.session_state.error)
        return
    st.session_state.log += result.events
    st.session_state.result = result
    st.query_params["thread"] = result.thread_id
    st.rerun()


# --------------------------------------------------------------------------- views


def sidebar(problems: list[str]) -> tuple[str, bool]:
    with st.sidebar:
        st.header("Talent Market Scout")
        user = st.text_input("Remember my preferences as", value="demo",
                             help="Your preferred pay currency is saved under this name and reused in later runs.")
        review = st.toggle("Let me review the search plan first", value=False,
                           help="Adds a second pause: approve, edit or re-plan the search before anything is fetched.")
        st.button("Start a new brief", on_click=reset, width="stretch")
        st.divider()
        if problems:
            st.error("Configuration needed:\n\n" + "\n\n".join(f"- {p}" for p in problems))
        else:
            models = get_runner().deps.llm.describe()  # what the runner really uses, as "<provider>:<model>"
            st.caption("Model: " + ", ".join(f"{role} `{spec}`" for role, spec in models.items()))
        result: RunResult | None = st.session_state.result
        if result:
            st.caption(f"Thread `{result.thread_id}` · resume from a terminal with "
                       f"`python -m talent_scout --resume {result.thread_id}`")
        st.caption("Job data: [The Adzuna API](https://www.adzuna.com). Every number in the brief is computed "
                   "from the postings listed in it.")
    return user.strip() or "demo", review


def request_view(user: str, review: bool, problems: list[str]) -> None:
    st.title("Talent Market Scout")
    st.write("Describe a hire in a few words. The agent asks if something is unclear, searches live job postings, "
             "and writes a brief on demand, pay and skills in which every number cites its evidence.")
    cols = st.columns(len(EXAMPLES) + 2)
    for col, example in zip(cols, EXAMPLES, strict=False):
        col.button(example, on_click=lambda e=example: st.session_state.update(request_text=e))

    with st.form("request"):
        text = st.text_input("Hiring request", key="request_text", placeholder="Role, location - e.g. Data Analyst, Bangalore")
        with st.expander("Optional details"):
            c1, c2, c3 = st.columns(3)
            seniority = c1.selectbox("Seniority", ["Any", "intern", "junior", "mid", "senior", "lead"])
            work_mode = c2.selectbox("Work mode", ["Any", "remote", "hybrid", "onsite"])
            currency = c3.selectbox("Report pay in", ["Local / saved preference", *SUPPORTED_CURRENCIES])
        submitted = st.form_submit_button("Build the brief", type="primary", disabled=bool(problems))

    if submitted:
        if not text.strip():
            st.warning("Type a role and a location, for example “Data Analyst, Bangalore”.")
            return
        form = {"seniority": seniority, "work_mode": work_mode, "currency": currency}
        form = {k: v for k, v in form.items() if v in {"intern", "junior", "mid", "senior", "lead", "remote", "hybrid",
                                                         "onsite", *SUPPORTED_CURRENCIES}}
        st.session_state.log = []
        run_step("Reading the request…", lambda cb: get_runner().start(
            text.strip(), form_details=form, user_id=user, review_plan=review, on_event=cb))


def previous_answers(thread_id: str) -> None:
    clarifications = get_runner().state(thread_id).get("clarifications") or []
    for qa in clarifications:
        st.markdown(md(f"- **{qa.question}** → {qa.answer}"))


def clarify_view(result: RunResult, pause: Pause) -> None:
    payload = pause.payload
    questions = payload["questions"]
    st.title("A quick check before searching")
    st.caption(md(f"Request: “{payload['request']}” · round {payload['round']} of {payload['max_rounds']}. "
                  "Answer what you can - blank answers let the agent use its best judgement."))
    if payload["round"] > 1:
        with st.expander("Earlier answers", expanded=True):
            previous_answers(result.thread_id)

    key = f"{result.thread_id}-r{payload['round']}"
    with st.form(f"clarify-{key}"):
        picked: list[tuple[str | None, str]] = []
        for i, q in enumerate(questions):
            options = q.get("options") or []
            if options:
                choice = st.radio(md(q["question"]), options, index=None, horizontal=True, key=f"{key}-c{i}")
                typed = st.text_input("…or type your own answer", key=f"{key}-t{i}")
            else:
                choice, typed = None, st.text_input(md(q["question"]), key=f"{key}-t{i}")
            picked.append((choice, typed))
        c1, c2, _ = st.columns([1, 1.6, 3])
        go = c1.form_submit_button("Continue", type="primary")
        skip = c2.form_submit_button("Skip - you decide")

    if go or skip:
        answers = ["" if skip else (typed.strip() or choice or "") for choice, typed in picked]
        run_step("Continuing with your answers…", lambda cb: get_runner().resume(result.thread_id, answers, on_event=cb))


def plan_view(result: RunResult, pause: Pause) -> None:
    payload, plan = pause.payload, pause.payload["plan"]
    settings = get_runner().deps.settings
    st.title("Review the search plan")
    st.write("Nothing has been fetched yet. Approve the plan, change it directly, or describe a change and let the "
             "agent re-plan.")
    st.info(md(payload["summary"]))
    if plan.get("rationale"):
        st.caption(md(plan["rationale"]))

    with st.form(f"plan-{result.thread_id}-{len(st.session_state.log)}"):
        titles = st.text_input("Job titles to search (comma-separated)", ", ".join(plan["title_variants"]))
        c1, c2, c3 = st.columns(3)
        location = c1.text_input("Location (blank = whole country)", plan.get("location") or "")
        scopes = ["city", "region", "country"]
        scope = c2.selectbox("Location type", scopes, index=scopes.index(plan["location_scope"]))
        distance = c3.number_input("Radius around a city (km)", 5, 100, int(plan.get("distance_km") or 25))
        c4, c5 = st.columns(2)
        days = c4.number_input("Posted within (days)", 7, 90, int(plan["max_days_old"]))
        target = c5.number_input("Target postings", 50, settings.max_postings_analysed, int(plan["target_postings"]))
        keywords = st.text_input("A relevant posting mentions one of", ", ".join(plan["relevance_keywords"]))
        exclude = st.text_input("Skip postings whose title contains", ", ".join(plan.get("exclude_keywords") or []))
        feedback = st.text_area("Or describe the change you want", disabled=not payload["can_revise"],
                                placeholder="e.g. focus on fintech companies, include analytics engineers",
                                help=None if payload["can_revise"] else "Re-planning limit reached.")
        b1, b2, b3, _ = st.columns([1.2, 1.2, 1.4, 2])
        approve = b1.form_submit_button("Approve and search", type="primary")
        edit = b2.form_submit_button("Search with my edits")
        revise = b3.form_submit_button("Re-plan with my note", disabled=not payload["can_revise"])

    if approve:
        decision: Any = "approve"
    elif edit:
        if not location.strip():
            scope = "country"
        elif scope == "country":  # a named place cannot be searched as "the whole country"
            scope = "city"
        edited = {"title_variants": titles, "location": location, "location_scope": scope,
                  "distance_km": distance, "max_days_old": days, "target_postings": target,
                  "relevance_keywords": keywords, "exclude_keywords": exclude}
        decision = {"action": "edit", "plan": edited}
    elif revise and feedback.strip():
        decision = {"action": "revise", "feedback": feedback.strip()}
    elif revise:
        st.warning("Write the change you want first.")
        return
    else:
        return
    run_step("Searching job postings…" if not revise else "Re-planning…",
             lambda cb: get_runner().resume(result.thread_id, decision, on_event=cb))


def brief_view(result: RunResult) -> None:
    brief: MarketBrief | None = result.brief
    if brief is None:
        st.error("The run ended without a brief.")
        return
    request, notes, outlook = brief.request, brief.run_notes, brief.hiring_outlook
    st.title(f"{request.role or 'Unknown role'} · {request.location}")
    if brief.status == "insufficient_data":
        st.warning(md(brief.summary))
    else:
        if brief.status == "fallback":
            st.info("The language model's output failed validation, so the narrative was assembled from the "
                    "computed facts by template. The numbers are unaffected.")
        salary = brief.market_data.salary if brief.market_data else None
        band = brief.recommendations.salary_band if brief.recommendations else None
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Hiring outlook", outlook.rating if outlook else "-")
        m2.metric("Postings analysed", f"{notes.postings_analysed:,}")
        m3.metric(f"Median annual pay ({salary.currency})" if salary else "Median annual pay",
                  format_money(salary.median, salary.currency) if salary and salary.median else "Not enough data")
        m4.metric("Suggested offer band", band.display if band else "Not enough data")
        if outlook:
            st.markdown(md(f"**{outlook.rating}** - {outlook.reason}"))

    d1, d2, _ = st.columns([1, 1, 4])
    slug = re.sub(r"[^a-z0-9]+", "-", f"{request.role or 'brief'} {request.location}".lower()).strip("-")
    d1.download_button("Download JSON", brief.model_dump_json(indent=2), f"{slug}.json", "application/json",
                       width="stretch")
    d2.download_button("Download Markdown", result.markdown or "", f"{slug}.md", "text/markdown",
                       width="stretch")

    tab_brief, tab_log, tab_json = st.tabs(["Brief", "Run log", "JSON"])
    with tab_brief:
        st.markdown(md(result.markdown or ""))
    with tab_log:
        if st.session_state.log:
            for event in st.session_state.log:
                st.markdown(md(f"- **{event.get('stage', '')}** · {event.get('text', '')}"))
        else:
            st.caption("The progress log is kept for runs started in this browser session; the run notes in the "
                       "brief record every search, question and assumption.")
    with tab_json:
        st.json(brief.model_dump(mode="json"), expanded=1)


# --------------------------------------------------------------------------- main


def main() -> None:
    export_secrets()
    settings = Settings.from_env()
    problems = settings.problems()
    if not problems:
        init_session()
    else:
        st.session_state.setdefault("result", None)
        st.session_state.setdefault("log", [])
        st.session_state.setdefault("error", None)
        st.session_state.setdefault("request_text", "")
    user, review = sidebar(problems)
    if st.session_state.error:
        st.error(st.session_state.error)

    result: RunResult | None = st.session_state.result
    if result is None:
        request_view(user, review, problems)
    elif result.status == "paused" and result.pause and result.pause.kind == "clarify":
        clarify_view(result, result.pause)
    elif result.status == "paused" and result.pause and result.pause.kind == "review_plan":
        plan_view(result, result.pause)
    elif result.status == "paused":
        st.json(result.pause.payload if result.pause else {})
    else:
        brief_view(result)


main()
