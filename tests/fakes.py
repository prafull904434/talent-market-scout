"""Offline doubles: a synthetic Adzuna HTTP transport and a scripted chat model.

The synthetic postings follow Adzuna's response schema (see the API's swagger
spec) and deliberately include the messy cases the agent must handle: reposted
duplicates, irrelevant titles, monthly INR pay, hourly USD pay, Adzuna-predicted
salaries, missing salaries and spelling variants of skills. They are test
fixtures only - sample briefs in samples/ come from the real API.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from talent_scout.schemas import (
    BatchTags,
    BriefDraft,
    ClarifyingQuestion,
    InsightDraft,
    PlanDraft,
    PostingTags,
    RequestInterpretation,
)

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)

# ─────────────────────────────────────────────────────────────── Adzuna


SKILLS = {
    "analyst": ["SQL", "Python", "Power BI", "PowerBI", "Excel", "Tableau", "Statistics", "Postgres", "PostgreSQL"],
    "engineer": ["Java", "Python", "AWS", "Kubernetes", "k8s", "React", "Node.js", "SQL", "Docker"],
    "welder": ["TIG welding", "MIG welding", "Blueprint reading"],
    "nurse": ["NMC registration", "Patient care", "Medication administration", "BLS", "Wound care", "Phlebotomy"],
}
COMPANIES = ["Acme Analytics Pvt Ltd", "Globex", "Initech", "Umbrella Corp", "Hooli", "Stark Industries",
             "Wayne Enterprises", "Soylent", "Tyrell", "Cyberdyne", "Wonka", "Gringotts", "Oscorp", "Vandelay",
             "Pied Piper", "Aperture", "Black Mesa", "Massive Dynamic", "Dunder Mifflin", "Prestige Worldwide"]

BRANDS = ["Nimbus", "Vertex", "Quantum", "Lumen", "Apex", "Zenith", "Orbit", "Cobalt", "Nova", "Helix",
          "Summit", "Atlas", "Pioneer", "Beacon", "Crimson", "Sterling", "Evergreen", "Falcon", "Harbor", "Ion"]
BRAND_SUFFIXES = ["Labs", "Systems", "Solutions", "Technologies", "Digital", "Partners", "Group", "Works"]


class FakeAdzuna:
    """httpx transport handler. `inventory(query, where, full_text)` -> how many ads exist for a query."""

    def __init__(self, inventory: Callable[[str, str | None, bool], int] | None = None,
                 fail: Callable[[int], int | None] | None = None, country_currency: str = "INR"):
        self.inventory = inventory or (lambda q, w, f: 120)
        self.fail = fail or (lambda n: None)
        self.calls = 0
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        self.requests.append(request)
        if status := self.fail(self.calls):
            headers = {"Retry-After": "0"} if status == 429 else {}
            return httpx.Response(status, json={"exception": "error"}, headers=headers)
        match = re.search(r"/jobs/(\w+)/search/(\d+)", request.url.path)
        country, page = match.group(1), int(match.group(2))
        params = request.url.params
        query = params.get("title_only") or params.get("what") or ""
        where = params.get("where")
        total = self.inventory(query.lower(), (where or "").lower() or None, bool(params.get("what")))
        per_page = int(params.get("results_per_page", 50))
        start = (page - 1) * per_page
        days = int(float(params.get("max_days_old", 30)))
        results = [make_job(query, where, i, country, days) for i in range(start, min(total, start + per_page))]
        return httpx.Response(200, json={"__CLASS__": "Adzuna::API::Response::JobSearchResults",
                                         "count": total, "mean": 0, "results": results})


def _slug(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "all").lower()).strip("-")


def make_job(query: str, where: str | None, i: int, country: str, max_days: int) -> dict[str, Any]:
    rng = random.Random(f"{query}|{where}|{i}")
    base_title = query.title() or "Job"
    family = next((k for k in SKILLS if k in query.lower()), "analyst")
    repost = i % 15 == 14  # a repost of the previous ad under a new id
    seed_i = i - 1 if repost else i
    rng_title = random.Random(f"{query}|{where}|{seed_i}")
    title = rng_title.choice([base_title, f"Senior {base_title}", f"{base_title} - SQL", f"Junior {base_title}",
                              f"Lead {base_title}", base_title])
    if seed_i % 10 == 9 and family == "analyst":
        title = "Data Entry Operator"  # matches 'data' but is a different job
    if rng_title.random() < 0.4:  # a few repeat employers, plus a long tail of one-off ones
        company = COMPANIES[rng_title.randrange(len(COMPANIES))]
    else:
        company = f"{rng_title.choice(BRANDS)} {rng_title.choice(BRAND_SUFFIXES)}"
    skills = rng_title.sample(SKILLS[family], k=min(4, len(SKILLS[family])))
    location = where or ("India" if country == "in" else "United States")
    job: dict[str, Any] = {
        "__CLASS__": "Adzuna::API::Response::Job",
        "id": f"{_slug(query)}-{_slug(where)}-{i}",
        "title": f"<strong>{title}</strong>" if i % 7 == 0 else title,
        "company": {"display_name": company},
        "location": {"display_name": location, "area": [country.upper(), location]},
        "created": (NOW - timedelta(days=rng.uniform(0, max_days))).isoformat().replace("+00:00", "Z"),
        "redirect_url": f"https://www.adzuna.example/land/ad/{i}",
        "category": {"label": "IT Jobs", "tag": "it-jobs"},
        "contract_time": "full_time",
        "salary_is_predicted": "0",
    }
    roll = rng_title.random()
    pay_text = ""
    if country == "in":
        if roll < 0.3:
            low = rng_title.randrange(500_000, 1_000_000, 50_000)
            job.update(salary_min=low, salary_max=low + 300_000)
        elif roll < 0.4:
            job.update(salary_min=40_000, salary_max=60_000)
            pay_text = " Salary: Rs 40,000 - 60,000 per month."
        elif roll < 0.8:
            job.update(salary_min=600_000, salary_max=700_000, salary_is_predicted="1")
    else:
        if roll < 0.35:
            low = rng_title.randrange(90_000, 140_000, 5_000)
            job.update(salary_min=low, salary_max=low + 30_000)
        elif roll < 0.45:
            job.update(salary_min=45, salary_max=60)
            pay_text = " Pay: $45-$60 per hour."
        elif roll < 0.8:
            job.update(salary_min=100_000, salary_max=110_000, salary_is_predicted="1")
    job["description"] = (f"We are hiring a {title} in {location}. Requirements: {', '.join(skills)}."
                          f"{pay_text} Hybrid working.")
    return job


def adzuna_http(fake: FakeAdzuna) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(fake))


# ─────────────────────────────────────────────────────────────── LLM


VAGUE = re.compile(r"not sure|whatever|any|don't know|no answer|you decide", re.IGNORECASE)
PLACES = {
    "bangalore": ("Bangalore", "city", "in", "Karnataka"),
    "pune": ("Pune", "city", "in", "Maharashtra"),
    "texas": ("Texas", "region", "us", None),
    "austin": ("Austin", "city", "us", "Texas"),
    "houston": ("Houston", "city", "us", "Texas"),
    "tokyo": ("Tokyo", "city", "jp", None),
    "manchester": ("Manchester", "city", "gb", "Greater Manchester"),
}


class FakeBrain:
    """Scripted 'model': deterministic answers per schema, overridable per test."""

    def __init__(self, overrides: dict[str, Callable[[list[BaseMessage], FakeBrain], Any]] | None = None):
        self.overrides = overrides or {}
        self.calls: list[str] = []
        self.tool_turns = 0
        self._ids = 0

    # -- structured output -----------------------------------------------------
    def respond(self, schema: type, messages: list[BaseMessage]) -> Any:
        self.calls.append(schema.__name__)
        handler = self.overrides.get(schema.__name__) or getattr(self, f"default_{schema.__name__}")
        return handler(messages, self)

    @staticmethod
    def default_RequestInterpretation(messages, brain) -> RequestInterpretation:
        system, text = messages[0].content, task_text(messages)
        can_ask = "cannot ask any more questions" not in system
        raw = re.search(r'Hiring request: "(.*)"', text).group(1)
        answers = dict(re.findall(r'\d+\. \[(\w+)\] .*? -> "(.*)"', text))
        role_part, _, place_part = raw.partition(",")
        role, place = role_part.strip(), place_part.strip().lower()
        role_answer, place_answer = answers.get("role", ""), answers.get("location", "")
        questions, assumptions = [], []
        ambiguous_role = role.lower() == "engineer"
        if ambiguous_role and role_answer and not VAGUE.search(role_answer):
            picked = role_answer.title()  # "Software" (an option) or "Software engineer" (typed)
            role, ambiguous_role = (picked if "Engineer" in picked else f"{picked} Engineer"), False
        if place_answer and not VAGUE.search(place_answer) and place_answer.lower() in PLACES:
            place = place_answer.lower()
        loc, scope, country, broader = PLACES.get(place, (place.title() or None, "city", "in", None))
        ambiguous_place = scope == "region" and not place_answer
        if ambiguous_role:
            if can_ask:
                question = ("Which engineering discipline?" if not role_answer
                            else "Could you pick one: software, civil or mechanical?")
                questions.append(ClarifyingQuestion(field="role", question=question,
                                                    options=["Software", "Civil", "Mechanical"]))
            else:
                role = "Software Engineer"
                assumptions.append("Assumed software engineering, the most common engineering ads.")
                ambiguous_role = False
        if ambiguous_place and can_ask and not role_answer:
            questions.append(ClarifyingQuestion(field="location", question="All of Texas or one city?",
                                                options=["All of Texas", "Austin", "Houston"]))
        return RequestInterpretation(
            role=role, role_is_ambiguous=ambiguous_role, location=loc, location_scope=scope,
            location_is_ambiguous=ambiguous_place and can_ask and not role_answer, country_code=country,
            broader_location=broader, seniority=None, work_mode=None, currency=None,
            questions=questions, assumptions=assumptions,
        )

    @staticmethod
    def default_PlanDraft(messages, brain) -> PlanDraft:
        role = re.search(r"Role: (.*)", task_text(messages)).group(1).strip()
        head = role.split()[-1].lower()
        variants = [role, f"Business Intelligence {head.title()}"] if head == "analyst" else [role]
        place = re.search(r"Location: (.*?) \(", task_text(messages)).group(1)
        aliases = {"Bangalore": ["Bengaluru"]}.get(place, [])
        return PlanDraft(title_variants=variants, relevance_keywords=[head], exclude_keywords=["entry"],
                         location_aliases=aliases, distance_km=30, max_days_old=30, target_postings=150,
                         rationale="test plan")

    @staticmethod
    def default_BatchTags(messages, brain) -> BatchTags:
        blocks = re.findall(r"\[id=(\S+)\] (.*?)\n(.*?)(?=\n\n\[id=|\Z)", task_text(messages), re.S)
        tags = []
        for posting_id, header, body in blocks:
            title = header.split(" | ")[0].lower()
            skills = re.search(r"Requirements: (.*?)\.", body)
            tags.append(PostingTags(
                posting_id=posting_id, relevant="entry" not in title,
                seniority="senior" if "senior" in title else "lead" if "lead" in title
                else "junior" if "junior" in title else "unknown",
                work_mode="hybrid" if "Hybrid" in body else "unknown",
                skills=[s.strip() for s in skills.group(1).split(",")] if skills else [],
                pay_period="month" if "per month" in body else "hour" if "per hour" in body else "unknown",
            ))
        return BatchTags(postings=tags)

    @staticmethod
    def default_BriefDraft(messages, brain) -> BriefDraft:
        facts = parse_fact_lines(task_text(messages))
        by_dim: dict[str, list] = {}
        for f in facts:
            by_dim.setdefault(f["dimension"], []).append(f)
        insights = [InsightDraft(dimension=dim, statement=items[0]["display"] + ".", fact_ids=[items[0]["id"]])
                    for dim, items in by_dim.items()]
        if len(by_dim.get("demand", [])) > 1:
            d = by_dim["demand"][1]
            insights.append(InsightDraft(dimension="demand", statement=d["display"] + ".", fact_ids=[d["id"]]))
        skills = [f["display"].split(":")[0] for f in by_dim.get("skills", [])][:4]
        has_distribution = any(f["display"].startswith("Median") for f in by_dim.get("compensation", []))
        common = next((re.search(r"'(.+?)'", f["display"]) for f in facts if f["display"].startswith("Most common")), None)
        return BriefDraft(
            summary="Demand for this role is steady across many employers. Pay transparency is limited.",
            insights=insights, recommended_title=common.group(1) if common else "Data Analyst",
            title_rationale="Most ads use this title.",
            salary_band="middle_50" if has_distribution else "none", salary_band_rationale="Standard offer.",
            lead_skills=skills, hiring_outlook="Competitive", outlook_reason="Many employers compete for this profile.",
        )

    # -- tool calling --------------------------------------------------------------
    def tool_turn(self, messages: list[BaseMessage]) -> AIMessage:
        self.tool_turns += 1
        if "tool_turn" in self.overrides:
            return self.overrides["tool_turn"](messages, self)
        instruction = next(m.content for m in messages if isinstance(m, HumanMessage))
        titles = re.findall(r"'([^']+)'", re.search(r"titles \[(.*?)\]", instruction).group(1))
        previous_calls = [m for m in messages if isinstance(m, AIMessage) and m.tool_calls]
        if not previous_calls:
            return AIMessage("", tool_calls=[self._call({"title": t}) for t in titles])
        if len(previous_calls) == 1:
            full = [m.content for m in messages if isinstance(m, ToolMessage) and ": 50 ads returned" in m.content
                    and "(page 1," in m.content]
            pages = [re.match(r"'(.*?)'", c).group(1) for c in full]
            if pages:
                return AIMessage("", tool_calls=[self._call({"title": t, "page": 2}) for t in pages])
        return AIMessage("Collected the postings for this round.")

    def _call(self, args: dict) -> dict:
        self._ids += 1
        return {"name": "search_jobs", "args": args, "id": f"call_{self._ids}", "type": "tool_call"}


FACT_LINE = re.compile(r"^(?P<id>[A-Z]\d+) \[(?P<dimension>\w+) \| (?P<confidence>\w+) confidence \| n=(?P<n>[\d,]+)\] "
                       r"(?P<display>.*)$", re.M)


def parse_fact_lines(text: str) -> list[dict[str, str]]:
    return [m.groupdict() for m in FACT_LINE.finditer(text)]


class FakeChatModel(BaseChatModel):
    brain: Any

    @property
    def _llm_type(self) -> str:
        return "fake-scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage("ok"))])

    def bind_tools(self, tools, **kwargs):
        return RunnableLambda(lambda msgs: self.brain.tool_turn(list(msgs)))

    def with_structured_output(self, schema, *, method=None, include_raw=False, **kwargs):
        def run(msgs):
            parsed = self.brain.respond(schema, list(msgs))
            return {"raw": AIMessage(""), "parsed": parsed, "parsing_error": None} if include_raw else parsed
        return RunnableLambda(run)


class FakeFactory:
    """Drop-in for LLMFactory."""

    def __init__(self, brain: FakeBrain, settings):
        self.brain, self.settings = brain, settings

    def for_purpose(self, purpose):
        return FakeChatModel(brain=self.brain)

    def fallback(self, purpose):
        return None

    def describe(self):
        return {"primary": "fake-scripted"}


def task_text(messages: list[BaseMessage]) -> str:
    """The original task message. Later human messages are validation feedback on a retry."""
    return next(m.content for m in messages if isinstance(m, HumanMessage))


def system_text(messages: list[BaseMessage]) -> str:
    return next((m.content for m in messages if isinstance(m, SystemMessage)), "")
