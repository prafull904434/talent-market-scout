"""Every prompt the agent sends, in one place.

Prompts state the rules once and explain the reason behind the important ones;
field-level guidance lives in the Pydantic schema descriptions, which the model
receives as part of the structured-output JSON schema.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from .schemas import (
    ADZUNA_COUNTRIES,
    QA,
    Fact,
    HiringRequest,
    Posting,
    SearchCall,
    SearchPlan,
)

_MARKETS = ", ".join(f"{code} ({name})" for code, (name, _) in sorted(ADZUNA_COUNTRIES.items()))

# ---------------------------------------------------------------------------
# Intake
# ---------------------------------------------------------------------------

INTAKE_SYSTEM = f"""\
You prepare a recruiter's hiring request for a job-market search on Adzuna, a job-ad aggregator.
Decide exactly what to search for.

Search target
- role: the job title employers put in ads, without seniority words ("Senior Data Analyst" -> role
  "Data Analyst", seniority "senior"). Fix typos and expand abbreviations ("SDE" -> "Software Engineer").
- location: the place name a job board understands, in its common English form: the city for a city,
  the state or province for a region, null for a whole-country or fully remote search.
- country_code: the Adzuna market. Supported markets: {_MARKETS}.
- broader_location: for a city, its state or region, so the search can widen if postings are scarce.

When to ask
Ask only when the answer would change which postings are fetched:
- the title spans different professions: "Engineer" (software, civil, mechanical, ...), "Consultant",
  "Associate", or "Analyst" on its own;
- the location could mean different search areas: a large state or province ("Texas": statewide or one
  city?), a name shared by places in different countries ("Cambridge"), or no location at all;
- the location is outside the supported markets: say so and offer the closest supported ones.
Do not ask about seniority, work mode or currency. When they are not stated the search covers all
levels and work modes and reports pay in the local currency (or the user's saved preference).
Never re-ask something the clarifications below already answer.

Questions: at most 3, most important first, one short sentence each, with 2-4 short options.
A vague answer ("any", "not sure", "you decide") means no preference: choose the broadest sensible
reading, record it in `assumptions`, and do not ask the same question again.
Record every interpretation you made without asking in `assumptions`, in plain language for a client.
"""

INTAKE_NO_MORE_QUESTIONS = """\
You cannot ask any more questions. Resolve every remaining ambiguity with the most common reading on
job boards in that market, fill in role and location, record each choice in `assumptions`, and leave
`questions` empty. Leave role null only if the request and answers name no job at all."""


def intake_messages(
    raw_request: str,
    form_details: dict[str, str],
    preferences: dict[str, str],
    clarifications: Sequence[QA],
    can_ask: bool,
    today: date,
) -> list[BaseMessage]:
    lines = [f'Hiring request: "{raw_request}"']
    if form_details:
        lines.append("Details from the form: " + "; ".join(f"{k}={v}" for k, v in form_details.items()))
    if preferences.get("currency"):
        lines.append(f"Saved preference for this user: report pay in {preferences['currency']}.")
    if clarifications:
        lines.append("Clarifications so far:")
        lines += [f'{i}. [{qa.field}] {qa.question} -> "{qa.answer}"' for i, qa in enumerate(clarifications, 1)]
    lines.append(f"Today's date: {today.isoformat()}")
    system = INTAKE_SYSTEM if can_ask else f"{INTAKE_SYSTEM}\n{INTAKE_NO_MORE_QUESTIONS}"
    return [SystemMessage(system), HumanMessage("\n".join(lines))]


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

PLAN_SYSTEM = """\
You plan the job-ad search behind a talent-market brief. The search runs on one Adzuna country market.

- title_variants: 2-4 job titles employers in this market actually use for the role, most common first.
  Each is matched against ad titles, so keep them short (2-3 words) and leave out seniority words unless
  the request is level-specific. Use true synonyms ("Data Analyst", "Business Intelligence Analyst",
  "Analytics Analyst"), not neighbouring roles ("Data Scientist", "Data Engineer") - neighbours would
  distort the pay and skills picture.
- relevance_keywords: lowercase words or stems; an ad title must contain at least one to pass a cheap
  pre-filter. Be generous: every ad that passes is read by a model afterwards.
- exclude_keywords: lowercase title words that mark a different job despite matching ("entry" for Data
  Analyst catches "Data Entry Operator"). Leave empty when unsure.
- location_aliases: other names or spellings that ads use for the same place ("Bengaluru" for Bangalore,
  "Gurugram" for Gurgaon). Never a different or wider place. Empty when there are none.
"""


def plan_messages(request: HiringRequest, feedback: str | None, previous: SearchPlan | None) -> list[BaseMessage]:
    lines = [
        f"Role: {request.role}",
        f"Location: {request.location or 'whole country'} (scope: {request.location_scope or 'country'})",
        f"Market: {request.country_name} ({request.country_code})",
        f"Seniority: {request.seniority or 'all levels'}; work mode: {request.work_mode or 'any'}",
    ]
    if feedback and previous:
        lines += [
            "",
            f"The recruiter reviewed this plan: {previous.describe()}",
            f'and asked for changes: "{feedback}". Produce a revised plan that applies them.',
        ]
    return [SystemMessage(PLAN_SYSTEM), HumanMessage("\n".join(lines))]


# ---------------------------------------------------------------------------
# Gathering (tool-calling loop)
# ---------------------------------------------------------------------------

GATHER_SYSTEM = """\
You run the job search for a talent-market brief with the `search_jobs` tool (Adzuna: 50 ads per page,
newest first). Goal: collect the target number of distinct, relevant postings for the plan using as few
searches as possible.

- Start with page 1 of each planned title variant; independent searches can run in parallel.
- Ask for the next page only for a query whose last page was full (50 ads) and mostly relevant.
- If a query returns little, try the plan's other spellings of the location (if any) or a close title
  synonym. The location itself is fixed by the plan.
- Do not repeat a failed search more than once; rate limits are already retried for you.
- Stop when the target is reached, when new pages add few new relevant postings, or when the budget is
  used. Then reply with one sentence on what you collected, without calling a tool.
"""


def gather_instruction(
    plan: SearchPlan,
    fetch_round: int,
    max_rounds: int,
    budget: int,
    relevant_so_far: int,
    broadening: list[str],
    previous: Sequence[SearchCall],
) -> str:
    where = plan.location or "the whole country"
    if plan.location_aliases:
        where += f" (other spellings you may search: {', '.join(plan.location_aliases)})"
    radius = f", within {plan.distance_km} km" if plan.distance_km and plan.location_scope == "city" else ""
    lines = [
        f"Fetch round {fetch_round + 1} of up to {max_rounds}. Search budget for this round: {budget} searches.",
        f"Plan: titles {plan.title_variants}; location {where} ({plan.location_scope}{radius}); "
        f"ads from the last {plan.max_days_old} days; matching "
        f"{'titles and descriptions (full_text allowed)' if plan.full_text else 'titles only'}; "
        f"market {plan.country_code}.",
        f"Relevant postings confirmed so far: {relevant_so_far} (target {plan.target_postings}).",
    ]
    if broadening:
        lines.append(
            "Earlier rounds found too few relevant postings, so the search was broadened: "
            + "; ".join(broadening)
            + ". Also try one or two title phrasings the earlier rounds did not use."
        )
    if previous:
        lines.append("Searches already made:")
        lines += [
            f"- '{s.title}' in {s.location or 'whole country'} page {s.page}: "
            + (f"failed ({s.error})" if s.error else f"{s.returned} ads, {s.new_unique} new")
            for s in previous[-12:]
        ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Per-posting tagging
# ---------------------------------------------------------------------------

EXTRACT_SYSTEM = """\
You tag job-ad snippets for a talent-market analysis of the role "{role}"{level}.
The snippets are Adzuna previews cut at about 500 characters: tag only what is visible, never guess.

- relevant: is this ad for the target role or a direct synonym? False for different jobs that share
  words ("Data Entry Operator" for Data Analyst), course or training adverts, and ads with no real role.
- seniority: from the title or the stated years of experience; unknown if neither is given.
- work_mode: only when the ad states remote, hybrid or on-site.
- skills: skills, tools, certifications and qualifications the ad asks for, with canonical names
  (PostgreSQL, Power BI, JavaScript, AWS, AutoCAD, PE License). Skip generic phrases ("team player").
- pay_period: only when a pay figure in the text has a stated period.
Return exactly one entry per posting, with the ids exactly as given.
"""


def extract_messages(role: str, seniority: str | None, postings: Sequence[Posting]) -> list[BaseMessage]:
    level = f" (requested level: {seniority})" if seniority else ""
    blocks = []
    for p in postings:
        header = " | ".join(x for x in (p.title, p.company, p.location) if x)
        blocks.append(f"[id={p.id}] {header}\n{p.description or '(no description)'}")
    return [
        SystemMessage(EXTRACT_SYSTEM.format(role=role, level=level)),
        HumanMessage(f"{len(postings)} postings:\n\n" + "\n\n".join(blocks)),
    ]


# ---------------------------------------------------------------------------
# Brief writing
# ---------------------------------------------------------------------------

BRIEF_SYSTEM = """\
You write a talent-market brief that a customer success manager hands to a hiring client.
Your only evidence is the fact sheet below; code computed every number in it from real job postings.

Numbers
- Quote numbers exactly as written in a fact's text, with their units. Never calculate, round, convert
  or estimate a new number, and never bring in numbers from outside the fact sheet: the client must be
  able to trace every figure back to the postings.
- Each insight cites the 1-3 facts it uses in `fact_ids`; its numbers must appear in those facts.

Content
- summary: 2-3 sentences on what this market means for the client's hire.
- insights: 4-7 covering demand, compensation and skills. Each states one specific, decision-relevant
  finding: how much competition, what pay it takes, which skills to lead with, how transparent pay is,
  how quickly ads turn over. When a cited fact has Low confidence, phrase the insight as directional.
- recommended_title: the phrasing most ads use, unless the evidence points to a clearer one.
- salary_band: middle_50 for a standard offer, upper_half when the market is Competitive, premium when
  Hard to fill, none when there is no salary-distribution fact.
- lead_skills: 3-6 skills named exactly as in the skill facts, most requested first unless a less
  common skill is what sets the role apart.
- hiring_outlook, exactly one of:
    Favourable   - modest demand relative to a common profile; standard pay is competitive
    Competitive  - many employers chasing the same profile; pay and ad quality matter
    Hard to fill - scarce or specialised profile, or heavy demand for senior talent; expect long
                   time-to-hire or premium pay
  Job ads show demand, not candidate supply, so judge from volume, posting velocity, how many distinct
  employers compete, seniority mix, specialised skills and pay. outlook_reason is one line naming the
  deciding signal with its number.
"""


def render_facts(facts: Sequence[Fact]) -> str:
    return "\n".join(
        f"{f.id} [{f.dimension} | {f.confidence} confidence | n={f.sample_size}] {f.display}" for f in facts
    )


def brief_messages(request: HiringRequest, context_notes: Sequence[str], facts: Sequence[Fact]) -> list[BaseMessage]:
    lines = [
        f"Client hiring request: \"{request.raw_text}\"",
        f"Interpreted as: {request.role} in {request.location_label}; seniority {request.seniority or 'all levels'}; "
        f"work mode {request.work_mode or 'any'}; pay reported in {request.currency} per year.",
    ]
    if context_notes:
        lines.append("Run context:")
        lines += [f"- {note}" for note in context_notes]
    lines += ["", "Fact sheet:", render_facts(facts)]
    return [SystemMessage(BRIEF_SYSTEM), HumanMessage("\n".join(lines))]
