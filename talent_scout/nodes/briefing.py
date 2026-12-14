"""Brief writing: LLM draft -> validation against the fact sheet -> MarketBrief.

The model writes prose and makes judgement calls (which findings matter, which
band, which outlook). Code attaches everything numeric: confidence tags and
posting counts come from the cited facts, the salary band from computed
percentiles, run notes from state. A draft is rejected (and re-asked with the
problems listed) if it cites unknown facts, uses a number that is not in the
facts it cites, names a skill that is not in the data, or breaks the format.

Degradation ladder: valid draft -> salvaged draft (invalid parts dropped) ->
template draft built from the facts alone -> insufficient-data brief.
"""

from __future__ import annotations

import re

from langgraph.runtime import Runtime

from ..analytics.facts import allowed_numbers, pct, unsupported_numbers
from ..analytics.salary import format_money, format_pay
from ..analytics.skills import canonical_skill
from ..deps import Deps
from ..llm import StructuredOutputError, structured_call
from ..progress import emit
from ..prompts import brief_messages
from ..render import render_markdown
from ..schemas import (
    BriefDraft,
    BriefRequest,
    DedupeReport,
    FactSheet,
    HiringOutlook,
    HiringRequest,
    Insight,
    InsightDraft,
    MarketBrief,
    Recommendations,
    RunNotes,
    SalaryBand,
    SkillRecommendation,
    SourcePosting,
)
from ..state import RunOptions, ScoutState

_CONFIDENCE_ORDER = {"High": 0, "Medium": 1, "Low": 2}
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'₹$£€(])")
_BANDS = {"middle_50": ("p25", "p75", "P25–P75"), "upper_half": ("median", "p75", "P50–P75"),
          "premium": ("p75", "p90", "P75–P90")}

METHOD_NOTES = [
    "Pay uses employer-stated salaries only (Adzuna's predicted salaries are excluded); each posting counts "
    "once, at the midpoint of its range, annualised.",
    "Skills are read from Adzuna's description snippets (about 500 characters per ad), so skills mentioned "
    "later in an ad are undercounted.",
    "Job ads measure demand, not candidate supply: the hiring outlook is inferred from demand-side signals.",
]


def write_brief(state: ScoutState, runtime: Runtime[RunOptions], *, deps: Deps) -> dict:
    sheet: FactSheet | None = state.get("facts")
    if sheet is None or sheet.stats.analysed == 0:
        brief = insufficient_brief(state, deps)
    else:
        draft, status, warnings = draft_brief(state, sheet, deps)
        brief = assemble(state, sheet, draft, status, warnings, deps)
    emit("brief", f"Brief ready: {brief.hiring_outlook.rating if brief.hiring_outlook else brief.status}")
    return {"brief": brief, "brief_markdown": render_markdown(brief), "status": "done"}


# --------------------------------------------------------------------------- drafting + validation


def context_notes(state: ScoutState) -> list[str]:
    notes = []
    for qa in state.get("clarifications") or []:
        notes.append(f'The user clarified "{qa.question}" -> "{qa.answer}".')
    for step in state.get("broaden_log") or []:
        notes.append(f"Search broadened (retry {step.level}): {'; '.join(step.changes)}.")
    coverage = (state.get("coverage") or [None])[-1]
    if coverage and not coverage.enough:
        notes.append(f"Only {coverage.relevant} relevant postings were found even after broadening (target "
                     f"{coverage.threshold}): treat the evidence as thin.")
    return notes


def validate_draft(draft: BriefDraft, sheet: FactSheet, request: HiringRequest) -> list[str]:
    facts = sheet.by_id()
    base = [request.raw_text, str(request.role or "")]
    every_number = allowed_numbers([f.display for f in sheet.facts] + base)
    problems: list[str] = []

    sentences = len([s for s in _SENTENCE_SPLIT.split(draft.summary.strip()) if s])
    if not 2 <= sentences <= 3:
        problems.append(f"summary has {sentences} sentence(s); write 2-3")
    for name in ("summary", "title_rationale", "salary_band_rationale", "outlook_reason"):
        if bad := unsupported_numbers(getattr(draft, name), every_number):
            problems.append(f"{name} uses numbers that are not in the fact sheet: {bad}")

    if len(draft.insights) < 3:
        problems.append(f"only {len(draft.insights)} insights; write 4-7")
    for i, insight in enumerate(draft.insights, 1):
        problems += insight_problems(i, insight, facts, base)
    missing_dims = {f.dimension for f in sheet.facts} - {ins.dimension for ins in draft.insights}
    if missing_dims:
        problems.append(f"no insight covers: {sorted(missing_dims)}")

    skill_keys = _skill_index(sheet)
    unknown = [s for s in draft.lead_skills if canonical_skill(s)[0] not in skill_keys]
    if unknown:
        problems.append(f"lead_skills not found in the skill facts: {unknown}")
    if skill_keys and not 3 <= len(draft.lead_skills) <= 6 and len(skill_keys) >= 3:
        problems.append(f"{len(draft.lead_skills)} lead_skills; give 3-6")

    has_distribution = sheet.stats.salary.median is not None and sheet.stats.salary.disclosed >= 3
    if draft.salary_band != "none" and not has_distribution:
        problems.append("there is no salary-distribution fact, so salary_band must be 'none'")
    if draft.salary_band == "none" and has_distribution:
        problems.append("a salary-distribution fact exists; choose middle_50, upper_half or premium")
    if not title_is_grounded(draft.recommended_title, sheet, request):
        problems.append(f"recommended_title '{draft.recommended_title}' is neither the requested role nor close to a "
                        "title seen in the postings (fact D5)")
    return problems


_TITLE_FILLER = {"senior", "junior", "lead", "principal", "staff", "associate", "head", "of", "and", "the", "i", "ii",
                 "iii", "sr", "jr", "-", "&", "/"}


def title_is_grounded(title: str, sheet: FactSheet, request: HiringRequest) -> bool:
    """A recommended title must share a core word with the request or with a title the postings use."""
    def words(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9+#.]+", text.lower()) if w not in _TITLE_FILLER}

    wanted = words(title)
    seen = [request.role or "", *(t.title for t in sheet.stats.top_titles)]
    return bool(wanted) and any(wanted & words(other) for other in seen if other)


def insight_problems(index: int, insight: InsightDraft, facts: dict, base: list[str]) -> list[str]:
    if not insight.fact_ids:
        return [f"insight {index} cites no facts"]
    unknown = [f for f in insight.fact_ids if f not in facts]
    if unknown:
        return [f"insight {index} cites unknown fact ids {unknown}"]
    allowed = allowed_numbers([facts[f].display for f in insight.fact_ids] + base)
    if bad := unsupported_numbers(insight.statement, allowed):
        return [f"insight {index} uses numbers not in its cited facts {insight.fact_ids}: {bad}"]
    return []


def draft_brief(state: ScoutState, sheet: FactSheet, deps: Deps) -> tuple[BriefDraft, str, list[str]]:
    request = state["request"]
    try:
        draft = structured_call(
            deps.llm, "brief", BriefDraft, brief_messages(request, context_notes(state), sheet.facts),
            validate=lambda d: validate_draft(d, sheet, request), label="brief",
        )
        return draft, "complete", []
    except StructuredOutputError as exc:
        if exc.last_parsed is not None:
            draft, dropped = salvage(exc.last_parsed, sheet, request)
            if draft.insights:
                return draft, "complete", [f"Brief writer output repaired after validation: {'; '.join(dropped)}"]
        return template_draft(sheet, request), "fallback", [
            f"Narrative generated from the facts by template because the model output failed validation ({exc})."
        ]


def salvage(draft: BriefDraft, sheet: FactSheet, request: HiringRequest) -> tuple[BriefDraft, list[str]]:
    """Keep every part of a rejected draft that passes validation; replace the rest from the template."""
    facts = sheet.by_id()
    base = [request.raw_text, str(request.role or "")]
    every_number = allowed_numbers([f.display for f in sheet.facts] + base)
    template = template_draft(sheet, request)
    dropped: list[str] = []
    insights = [ins for i, ins in enumerate(draft.insights, 1) if not insight_problems(i, ins, facts, base)]
    if len(insights) < len(draft.insights):
        dropped.append(f"{len(draft.insights) - len(insights)} insight(s) with untraceable numbers dropped")
    update: dict = {"insights": insights}
    for name in ("summary", "title_rationale", "salary_band_rationale", "outlook_reason"):
        if unsupported_numbers(getattr(draft, name), every_number):
            update[name] = getattr(template, name)
            dropped.append(f"{name} replaced")
    skill_keys = _skill_index(sheet)
    lead = [s for s in draft.lead_skills if canonical_skill(s)[0] in skill_keys]
    update["lead_skills"] = lead if len(lead) >= min(3, len(skill_keys)) else template.lead_skills
    has_distribution = sheet.stats.salary.median is not None and sheet.stats.salary.disclosed >= 3
    if (draft.salary_band == "none") == has_distribution:
        update["salary_band"] = template.salary_band
    if not title_is_grounded(draft.recommended_title, sheet, request):
        update["recommended_title"], update["title_rationale"] = template.recommended_title, template.title_rationale
        dropped.append("recommended title replaced by the most common posting title")
    return draft.model_copy(update=update), dropped


def template_draft(sheet: FactSheet, request: HiringRequest) -> BriefDraft:
    """Deterministic narrative from the facts (used when the model output is unusable)."""
    stats, facts = sheet.stats, sheet.facts
    salary = stats.salary
    role, where = request.role or "this role", request.location_label
    summary = f"We analysed {stats.analysed} relevant {role} postings in {where} from Adzuna."
    if salary.median is not None and salary.disclosed >= 3:
        summary += (f" {pct(salary.disclosed, stats.analysed)} of postings state pay, with a median of "
                    f"{format_money(salary.median, salary.currency)}/yr.")
    else:
        summary += f" Only {salary.disclosed} postings state pay, too few for a salary range."
    pick = [f for f in facts if f.id in {"D1", "D3", "D4", "C1", "C2", "S1", "S2", "S3"}]
    insights = [InsightDraft(dimension=f.dimension, statement=f.display + ".", fact_ids=[f.id]) for f in pick]
    rating, reason = heuristic_outlook(sheet)
    top_title = stats.top_titles[0].title if stats.top_titles else (request.role or "")
    has_distribution = salary.median is not None and salary.disclosed >= 3
    band = {"Favourable": "middle_50", "Competitive": "upper_half", "Hard to fill": "premium"}[rating]
    return BriefDraft(
        summary=summary, insights=insights, recommended_title=top_title,
        title_rationale="The most common title phrasing among the analysed postings.",
        salary_band=band if has_distribution else "none",
        salary_band_rationale="Band position follows the hiring outlook." if has_distribution else
        "Too few postings state pay to recommend a band.",
        lead_skills=[s.skill for s in stats.skills[:5]],
        hiring_outlook=rating, outlook_reason=reason,
    )


def heuristic_outlook(sheet: FactSheet) -> tuple[str, str]:
    stats = sheet.stats
    stated = sum(v for k, v in stats.seniority_mix.items() if k != "unknown")
    senior = stats.seniority_mix.get("senior", 0) + stats.seniority_mix.get("lead", 0)
    if stated >= 10 and senior / stated >= 0.6:
        return "Hard to fill", f"{pct(senior, stated)} of postings that state a level are senior or lead."
    if stats.distinct_employers >= 30 and stats.recency.last_7_days / max(stats.analysed, 1) >= 0.3:
        return "Competitive", (f"{stats.distinct_employers} distinct employers are hiring and "
                               f"{pct(stats.recency.last_7_days, stats.analysed)} of ads are under a week old.")
    return "Favourable", f"{stats.analysed} relevant postings from {stats.distinct_employers} employers show no strong competition signal."


def _skill_index(sheet: FactSheet) -> dict[str, object]:
    return {canonical_skill(s.skill)[0]: s for s in sheet.stats.skills[:12]}


# --------------------------------------------------------------------------- assembly


def assemble(state: ScoutState, sheet: FactSheet, draft: BriefDraft, status: str,
             warnings: list[str], deps: Deps) -> MarketBrief:
    request: HiringRequest = state["request"]
    facts = sheet.by_id()
    insights = []
    for ins in draft.insights:
        cited = [facts[f] for f in ins.fact_ids if f in facts]
        if not cited:
            continue
        examples = list(dict.fromkeys(pid for f in cited for pid in f.posting_ids))[:5]
        insights.append(Insight(
            dimension=ins.dimension, statement=ins.statement,
            confidence=max((f.confidence for f in cited), key=_CONFIDENCE_ORDER.get),
            postings=min(f.sample_size for f in cited), fact_ids=[f.id for f in cited],
            example_posting_ids=examples,
        ))

    salary = sheet.stats.salary
    band = None
    if draft.salary_band in _BANDS and salary.median is not None:
        low_key, high_key, label = _BANDS[draft.salary_band]
        low, high = getattr(salary, low_key), getattr(salary, high_key)
        distribution = next((f for f in sheet.facts if f.label == "Annual salary distribution"), None)
        if low is not None and high is not None:
            band = SalaryBand(
                low=round(low), high=round(high), currency=salary.currency,
                basis=f"{label} of {salary.disclosed} postings that state pay",
                confidence=distribution.confidence if distribution else "Low",
                display=f"{format_money(low, salary.currency)} – {format_money(high, salary.currency)} per year",
            )

    skills = _skill_index(sheet)
    lead = []
    for name in draft.lead_skills:
        stat = skills.get(canonical_skill(name)[0])
        if stat and stat.skill not in {s.skill for s in lead}:
            lead.append(SkillRecommendation(skill=stat.skill, postings=stat.postings, share=round(stat.share, 3)))

    return MarketBrief(
        request=brief_request(request),
        summary=draft.summary,
        hiring_outlook=HiringOutlook(rating=draft.hiring_outlook, reason=draft.outlook_reason),
        insights=insights,
        recommendations=Recommendations(
            job_title=draft.recommended_title, job_title_rationale=draft.title_rationale,
            salary_band=band, salary_band_rationale=draft.salary_band_rationale, lead_skills=lead,
        ),
        market_data=sheet.stats,
        facts=sheet.facts,
        run_notes=run_notes(state, deps, sheet, warnings),
        sources=sources(state, request),
        status=status,
    )


def insufficient_brief(state: ScoutState, deps: Deps) -> MarketBrief:
    request: HiringRequest = state["request"]
    log = state.get("search_log") or []
    failed = [c for c in log if c.error]
    if not request.role:
        reason = "The request did not name a role, so no search was run. Try again with a job title."
    elif not request.country_code:
        reason = "The location is outside Adzuna's 19 markets, so no job data was available."
    elif any("credentials" in (c.error or "") for c in failed):
        reason = "Adzuna rejected the API credentials, so no postings could be fetched."
    elif log and len(failed) == len(log):
        reason = f"All {len(log)} Adzuna searches failed (rate limits, timeouts or errors); no postings were analysed."
    else:
        retries = len(state.get("broaden_log") or [])
        reason = (f"No relevant postings for {request.role} were found in {request.location_label}, even after "
                  f"{retries} broadening retr{'y' if retries == 1 else 'ies'}. The role may be too niche for this "
                  f"market, or advertised under a different title.")
    return MarketBrief(
        request=brief_request(request), summary=reason, hiring_outlook=None, insights=[],
        recommendations=None, market_data=None, facts=[],
        run_notes=run_notes(state, deps, None, [reason]), sources=[], status="insufficient_data",
    )


def brief_request(request: HiringRequest) -> BriefRequest:
    return BriefRequest(
        raw_text=request.raw_text, role=request.role, location=request.location_label,
        country=request.country_name, seniority=request.seniority or "all levels",
        work_mode=request.work_mode or "any", currency=request.currency,
    )


def run_notes(state: ScoutState, deps: Deps, sheet: FactSheet | None, extra_warnings: list[str]) -> RunNotes:
    request: HiringRequest = state["request"]
    notes = state.get("notes") or []
    assumptions = list(request.assumptions)
    assumptions += [n.text for n in notes if n.kind == "assumption"]
    for step in state.get("broaden_log") or []:
        assumptions.append(f"Search broadened (retry {step.level}): {'; '.join(step.changes)}.")
    if sheet is not None:
        assumptions += METHOD_NOTES
    warnings = [n.text for n in notes if n.kind == "warning"] + extra_warnings
    coverage = (state.get("coverage") or [None])[-1]
    if coverage and not coverage.enough and sheet is not None:
        warnings.append(f"Only {coverage.relevant} relevant postings were found after "
                        f"{len(state.get('broaden_log') or [])} broadening retries (threshold "
                        f"{coverage.threshold}); findings are directional.")
    failed = [c for c in state.get("search_log") or [] if c.error]
    if failed:
        warnings.append(f"{len(failed)} Adzuna search(es) failed: " + "; ".join(sorted({c.error for c in failed}))[:400])
    recency = sheet.stats.recency if sheet else None
    window = (f"{recency.oldest:%Y-%m-%d} to {recency.newest:%Y-%m-%d}"
              if recency and recency.oldest and recency.newest else "n/a")
    return RunNotes(
        questions_asked=state.get("clarifications") or [],
        plan=state.get("plan"),
        plan_review=state.get("plan_review_log") or [],
        searches=state.get("search_log") or [],
        broadening=state.get("broaden_log") or [],
        coverage=state.get("coverage") or [],
        dedupe=state.get("dedupe") or DedupeReport(),
        postings_analysed=sheet.stats.analysed if sheet else 0,
        data_window=window,
        assumptions=list(dict.fromkeys(assumptions)),
        warnings=list(dict.fromkeys(warnings)),
        models=deps.llm.describe(),
        generated_at=deps.clock(),
    )


def sources(state: ScoutState, request: HiringRequest) -> list[SourcePosting]:
    postings = state.get("postings") or {}
    extractions = state.get("extractions") or {}
    relevant = [postings[i] for i in state.get("candidate_ids") or [] if (t := extractions.get(i)) and t.relevant]
    return [
        SourcePosting(id=p.id, title=p.title, company=p.company, location=p.location, created=p.created,
                      pay=format_pay(p, request.local_currency, extractions.get(p.id)), url=p.url)
        for p in relevant
    ]
