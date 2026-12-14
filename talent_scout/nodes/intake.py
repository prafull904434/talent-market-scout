"""Intake and clarification - human-in-the-loop pause #1.

`intake` interprets the request (LLM, structured output) and code decides what
is still blocking. `clarify` pauses the graph with `interrupt()`; the run
resumes in the same node with the user's answers (`Command(resume=...)`), the
answers are appended to state, and control returns to `intake`, which
re-interprets the request with every answer so far. After
`max_clarify_rounds` pauses intake stops asking and proceeds on recorded
assumptions, so a user who keeps answering "not sure" cannot loop forever.
"""

from __future__ import annotations

import re
from typing import Any

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from ..deps import Deps
from ..llm import StructuredOutputError, structured_call
from ..memory import load_preferences, save_preferences
from ..progress import emit
from ..prompts import intake_messages
from ..schemas import (
    ADZUNA_COUNTRIES,
    QA,
    SUPPORTED_CURRENCIES,
    ClarifyingQuestion,
    HiringRequest,
    RequestInterpretation,
    RunNote,
)
from ..state import RunOptions, ScoutState

# --------------------------------------------------------------------------- intake


def intake(state: ScoutState, runtime: Runtime[RunOptions], *, deps: Deps) -> dict:
    raw = state["raw_request"].strip()
    form = {k: v for k, v in (state.get("form_details") or {}).items() if v}
    clarifications = state.get("clarifications") or []
    rounds_used = state.get("clarify_rounds", 0)
    can_ask = rounds_used < deps.settings.max_clarify_rounds
    preferences = load_preferences(runtime.store, runtime.context.user_id)
    emit("intake", "Interpreting the request" + (f" with {len(clarifications)} answer(s)" if clarifications else ""))

    notes: list[RunNote] = []
    try:
        interpretation = structured_call(
            deps.llm, "intake", RequestInterpretation,
            intake_messages(raw, form, preferences, clarifications, can_ask, deps.clock().date()),
            label="intake",
        )
    except StructuredOutputError as exc:
        interpretation = heuristic_interpretation(raw, clarifications)
        notes.append(RunNote(kind="warning", source="intake",
                             text=f"Request read by a simple fallback parser because the model failed ({exc})."))

    request = resolve_request(raw, form, preferences, interpretation)
    questions = blocking_questions(interpretation, clarifications) if can_ask else []
    unsettled = [qa.field for qa in clarifications if qa.round == rounds_used and is_vague(qa.answer)]
    still_unclear = interpretation.questions or interpretation.role_is_ambiguous or interpretation.location_is_ambiguous
    if not can_ask and (unsettled or still_unclear):
        about = " and ".join(dict.fromkeys(unsettled)) or "the request"
        request.assumptions.append(
            f"Stopped asking after {rounds_used} clarification round(s) without a clear answer on {about}; "
            "proceeded with the most common interpretation."
            if rounds_used else "Clarifying questions are switched off; proceeded with the most common interpretation."
        )
    if request.currency_source == "request":
        save_preferences(runtime.store, runtime.context.user_id, currency=request.currency)

    if questions:
        emit("intake", f"Need {len(questions)} clarification(s) before searching")
    else:
        emit("intake", f"Searching for {request.role or '?'} in {request.location_label}")
    return {"request": request, "pending_questions": questions, "notes": notes, "status": "running"}


def resolve_request(
    raw: str, form: dict[str, str], preferences: dict[str, Any], interp: RequestInterpretation
) -> HiringRequest:
    """Deterministic post-processing of the LLM interpretation into the canonical request."""
    assumptions = list(interp.assumptions)
    country = interp.country_code if interp.country_code in ADZUNA_COUNTRIES else None
    local = ADZUNA_COUNTRIES[country][1] if country else "USD"

    requested = (form.get("currency") or interp.currency or "").upper() or None
    if requested and requested in SUPPORTED_CURRENCIES:
        currency, source = requested, "request"
    elif preferences.get("currency") in SUPPORTED_CURRENCIES:
        currency, source = preferences["currency"], "preference"
        if currency != local:
            assumptions.append(f"Pay converted to {currency}, your saved currency preference.")
    else:
        currency, source = local, "local"
    if requested and requested not in SUPPORTED_CURRENCIES:
        assumptions.append(f"{requested} is not supported for conversion; pay is reported in {currency}.")

    seniority = form.get("seniority") or interp.seniority
    work_mode = form.get("work_mode") or interp.work_mode
    if not seniority:
        assumptions.append("No seniority given: postings at all levels were analysed.")

    scope = interp.location_scope or ("country" if country and not interp.location else None)
    return HiringRequest(
        raw_text=raw,
        role=(interp.role or "").strip() or None,
        location=interp.location if scope != "country" else None,
        location_scope=scope,
        country_code=country,
        broader_location=interp.broader_location,
        seniority=seniority,
        work_mode=work_mode,
        currency=currency,
        currency_source=source,
        assumptions=_unique(assumptions),
    )


def blocking_questions(interp: RequestInterpretation, clarifications: list[QA]) -> list[ClarifyingQuestion]:
    """The model's questions, plus guaranteed questions for blockers it missed, minus repeats."""
    questions = list(interp.questions)
    asked_fields = {qa.field for qa in clarifications}
    present = {q.field for q in questions}

    def ensure(question: ClarifyingQuestion) -> None:
        if question.field not in present and question.field not in asked_fields:
            questions.append(question)
            present.add(question.field)

    if not interp.role:
        ensure(ClarifyingQuestion(field="role", question="Which role are you hiring for?",
                                  options=["Software Engineer", "Data Analyst", "Sales Executive"]))
    elif interp.role_is_ambiguous and not clarifications:
        ensure(ClarifyingQuestion(field="role", question=f"Which kind of {interp.role} do you mean?", options=[]))
    if interp.country_code and interp.country_code not in ADZUNA_COUNTRIES:
        ensure(ClarifyingQuestion(
            field="country",
            question="Adzuna has no job data for that country. Which supported market should I use instead?",
            options=["United States", "United Kingdom", "India", "Germany"],
        ))
    elif not interp.country_code and not interp.location:
        ensure(ClarifyingQuestion(field="location", question="Where is the role based (city, state or country)?",
                                  options=[]))
    elif interp.location_is_ambiguous and interp.location and not clarifications:
        ensure(ClarifyingQuestion(
            field="location",
            question=f"Should I search all of {interp.location}, or a specific city?",
            options=[f"All of {interp.location}"],
        ))

    asked_before = {_norm(qa.question) for qa in clarifications}
    unique: list[ClarifyingQuestion] = []
    for q in questions:
        if _norm(q.question) not in asked_before and _norm(q.question) not in {_norm(u.question) for u in unique}:
            unique.append(q)
    return unique[:3]


# --------------------------------------------------------------------------- clarify (pause)


def clarify(state: ScoutState, runtime: Runtime[RunOptions], *, deps: Deps) -> dict:
    """Pause the run and wait for answers. Everything before interrupt() re-runs on resume, so it is pure."""
    questions = state.get("pending_questions") or []
    round_no = state.get("clarify_rounds", 0) + 1
    answer = interrupt({
        "kind": "clarify",
        "round": round_no,
        "max_rounds": deps.settings.max_clarify_rounds,
        "request": state["raw_request"],
        "questions": [q.model_dump() for q in questions],
    })
    qas = pair_answers(questions, answer, round_no)
    emit("clarify", "; ".join(f"{qa.field}: {qa.answer}" for qa in qas))
    return {"clarifications": qas, "clarify_rounds": round_no, "pending_questions": []}


NO_ANSWER = "(no answer - use your best judgement)"
_VAGUE = re.compile(
    r"(?:not sure|unsure|no idea|(?:i )?don'?t know|dunno|idk|any(?:thing|where|one)?|whatever|either|"
    r"(?:you|u) (?:decide|choose|pick)|up to you|no preference|doesn'?t matter|skip|n/?a|none|-+|\?+)",
    re.IGNORECASE,
)


def is_vague(answer: str) -> bool:
    """True for non-answers ("not sure", "you decide", blank). Partial answers are not vague."""
    text = (answer or "").strip().strip(".!").strip()
    return not text or text == NO_ANSWER or bool(_VAGUE.fullmatch(text))


def pair_answers(questions: list[ClarifyingQuestion], answer: Any, round_no: int) -> list[QA]:
    """Accept answers as a list (in order), a dict (by index or field) or one free-text string."""
    answers: list[str]
    if isinstance(answer, dict):
        answers = []
        for i, q in enumerate(questions):
            value = answer.get(str(i), answer.get(i, answer.get(q.field)))
            answers.append(str(value).strip() if value not in (None, "") else NO_ANSWER)
    elif isinstance(answer, (list, tuple)):
        answers = [str(a).strip() or NO_ANSWER for a in answer] + [NO_ANSWER] * len(questions)
    else:
        text = str(answer or "").strip()
        answers = [text or NO_ANSWER] + ["(see the answer to the first question)"] * len(questions)
    return [
        QA(round=round_no, field=q.field, question=q.question, answer=answers[i])
        for i, q in enumerate(questions)
    ]


# --------------------------------------------------------------------------- degraded mode

_CITY_COUNTRY = {
    "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in", "pune": "in", "hyderabad": "in",
    "chennai": "in", "gurgaon": "in", "noida": "in", "london": "gb", "manchester": "gb", "new york": "us",
    "san francisco": "us", "austin": "us", "texas": "us", "california": "us", "toronto": "ca",
    "sydney": "au", "melbourne": "au", "berlin": "de", "munich": "de", "paris": "fr", "singapore": "sg",
}
_COUNTRY_WORDS = {name.lower(): code for code, (name, _) in ADZUNA_COUNTRIES.items()} | {
    "uk": "gb", "usa": "us", "us": "us", "america": "us", "england": "gb",
}


def heuristic_interpretation(raw: str, clarifications: list[QA]) -> RequestInterpretation:
    """'Role, Location' parser used only when the model is unavailable."""
    text = " ".join([raw] + [qa.answer for qa in clarifications])
    parts = [p.strip() for p in re.split(r",| in | at ", raw, maxsplit=1) if p.strip()]
    lowered = text.lower()
    country = next((c for word, c in {**_COUNTRY_WORDS, **_CITY_COUNTRY}.items()
                    if re.search(rf"\b{re.escape(word)}\b", lowered)), None)
    location = parts[1] if len(parts) > 1 else None
    return RequestInterpretation(
        role=parts[0] if parts else None, role_is_ambiguous=False,
        location=location, location_scope="city" if location else None,
        location_is_ambiguous=False, country_code=country, broader_location=None,
        seniority=None, work_mode=None, currency=None,
        questions=[], assumptions=["Request parsed as 'role, location' without the language model."],
    )


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(i for i in items if i))
