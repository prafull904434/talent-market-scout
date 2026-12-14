"""Statistics -> numbered, citable facts with confidence tags, plus the number check.

The LLM never computes a number. Code computes every statistic, writes it into a
`Fact.display` string, and the brief writer may only quote numbers that appear
in the facts it cites (enforced by `unsupported_numbers`).

Confidence thresholds, applied to each fact's sample size n:

    High    n >= 40 and no consistency problem
    Medium  15 <= n < 40, or n >= 40 with a consistency problem
    Low     n < 15 (directional only)

Why: the worst-case 95% margin of error on a share is 1.96 * sqrt(0.25 / n),
about +/-15 points at n = 40 and +/-25 points at n = 15; below 15 a single
posting moves a share by more than 6 points. Consistency problems that cap a
fact at Medium:
  * salary spread: interquartile range wider than the median itself
  * more than a third of salary values re-scaled from hourly/daily/monthly
  * the search was widened beyond the requested location
  * more than a quarter of postings tagged by the keyword fallback, not the LLM
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime

from ..schemas import (
    Confidence,
    DedupeReport,
    Fact,
    FactSheet,
    HiringRequest,
    MarketStats,
    Posting,
    PostingExtraction,
    SalaryStats,
    SearchCall,
    SearchPlan,
)
from .postings import employer_stats, recency_stats, title_stats
from .salary import PERIOD_FACTORS, FxProvider, format_money, salary_stats
from .skills import count_skills

HIGH_MIN_N = 40
MEDIUM_MIN_N = 15
SALARY_MIN_N = 3  # fewer stated salaries than this -> no distribution fact at all
MAX_SKILL_FACTS = 12


def grade(n: int, problems: list[str] | None = None) -> tuple[Confidence, str]:
    """Confidence tag + the reason, from sample size and consistency problems."""
    problems = [p for p in (problems or []) if p]
    if n < MEDIUM_MIN_N:
        return "Low", f"n={n} < {MEDIUM_MIN_N}: thin evidence, directional only"
    if n < HIGH_MIN_N:
        reason = f"n={n} (between {MEDIUM_MIN_N} and {HIGH_MIN_N - 1})"
        return "Medium", reason + (f"; {'; '.join(problems)}" if problems else "")
    if problems:
        return "Medium", f"n={n} but {'; '.join(problems)}"
    return "High", f"n={n} >= {HIGH_MIN_N} with consistent evidence"


def pct(part: float, whole: float) -> str:
    return f"{round(100 * part / whole) if whole else 0}%"


def _mix(counter: Counter[str], total: int) -> str:
    return ", ".join(f"{label} {pct(n, total)}" for label, n in counter.most_common() if n)


def market_total(search_log: list[SearchCall], plan: SearchPlan) -> tuple[int | None, str | None]:
    """Adzuna's `count` for the primary title at the originally requested scope (first round)."""
    primary = plan.title_variants[0].lower() if plan.title_variants else ""
    first_round = [s for s in search_log if s.fetch_round == 0 and s.error is None and s.market_total is not None]
    for call in first_round:
        if call.title.lower() == primary and not call.full_text:
            return call.market_total, call.title
    if first_round:
        best = max(first_round, key=lambda s: s.market_total or 0)
        return best.market_total, best.title
    return None, None


def build_fact_sheet(
    *,
    request: HiringRequest,
    plan: SearchPlan,
    relevant: list[Posting],
    extractions: dict[str, PostingExtraction],
    search_log: list[SearchCall],
    dedupe_report: DedupeReport,
    judged_irrelevant: int,
    fx: FxProvider,
    now: datetime,
    location_widened: bool,
) -> FactSheet:
    n = len(relevant)
    ids = [p.id for p in relevant]
    scope_problem = (
        f"includes postings from {plan.location or request.country_name}, wider than {request.location}"
        if location_widened
        else ""
    )
    fallback_count = sum(1 for i in ids if (t := extractions.get(i)) and t.source == "lexicon_fallback")
    fallback_share = fallback_count / n if n else 0.0
    tagging_problem = f"{pct(fallback_count, n)} of postings tagged by keyword fallback" if fallback_share > 0.25 else ""

    total, total_query = market_total(search_log, plan)
    recency = recency_stats(relevant, now)
    top_employers, distinct = employer_stats(relevant)
    titles = title_stats(relevant)
    seniority = Counter(t.seniority for i in ids if (t := extractions.get(i)))
    work_mode = Counter(t.work_mode for i in ids if (t := extractions.get(i)))
    salary = salary_stats(relevant, extractions, request.local_currency, request.currency, fx)
    skills = count_skills(extractions, ids)

    stats = MarketStats(
        analysed=n,
        market_total=total,
        market_total_query=total_query,
        recency=recency,
        distinct_employers=distinct,
        top_employers=top_employers,
        top_titles=titles,
        seniority_mix=dict(seniority),
        work_mode_mix=dict(work_mode),
        salary=salary,
        skills=skills,
        lexicon_fallback_share=round(fallback_share, 3),
    )

    facts: list[Fact] = []

    def add(prefix: str, dimension, label: str, display: str, sample: int, support: int,
            problems: list[str], posting_ids: list[str]) -> None:
        number = sum(1 for f in facts if f.id.startswith(prefix)) + 1
        confidence, reason = grade(sample, problems)
        facts.append(Fact(
            id=f"{prefix}{number}", dimension=dimension, label=label, display=display,
            sample_size=sample, support=support, confidence=confidence,
            confidence_reason=reason, posting_ids=posting_ids[:10],
        ))

    # ── Demand & volume ──────────────────────────────────────────────────
    add("D", "demand", "Relevant postings analysed",
        f"{n} relevant postings analysed ({dedupe_report.fetched} fetched, "
        f"{dedupe_report.near_duplicates} near-duplicates removed, {judged_irrelevant} judged not relevant)",
        n, n, [scope_problem], ids)
    if total is not None:
        where = plan.location or request.country_name
        confidence_problem = "raw Adzuna index count (includes duplicates and loosely matching ads)"
        add("D", "demand", "Market-wide ad count",
            f"Adzuna lists {total:,} ads matching '{total_query}' in {where} (last {plan.max_days_old} days)",
            total, total, [confidence_problem], [])
    if recency.median_age_days is not None:
        add("D", "demand", "Posting recency",
            f"{recency.last_7_days} of {n} postings ({pct(recency.last_7_days, n)}) were posted in the last "
            f"7 days; median posting age {recency.median_age_days:g} days",
            n, recency.last_7_days, [scope_problem], ids)
    if top_employers:
        top5 = top_employers[:5]
        top5_total = sum(e.postings for e in top5)
        add("D", "demand", "Hiring employers",
            f"{distinct} distinct employers; top {len(top5)}: "
            + ", ".join(f"{e.employer} ({e.postings})" for e in top5)
            + f" = {pct(top5_total, n)} of postings",
            n, top5_total, [scope_problem],
            [p.id for p in relevant if p.company in {e.employer for e in top5}])
    if titles:
        lead = titles[0]
        rest = ", ".join(f"'{t.title}' ({t.postings})" for t in titles[1:4])
        add("D", "demand", "Job-title phrasing",
            f"Most common title: '{lead.title}' ({lead.postings} of {n} postings, {pct(lead.postings, n)})"
            + (f"; then {rest}" if rest else ""),
            n, lead.postings, [scope_problem], [])
    known_level = {k: v for k, v in seniority.items() if k != "unknown"}
    stated = sum(known_level.values())
    if stated >= 3:
        add("D", "demand", "Seniority mix",
            f"Seniority stated or implied in {stated} of {n} postings: {_mix(Counter(known_level), stated)}",
            stated, stated, [scope_problem, tagging_problem], [])
    known_mode = {k: v for k, v in work_mode.items() if k != "unknown"}
    stated_mode = sum(known_mode.values())
    if stated_mode >= 3:
        add("D", "demand", "Work mode",
            f"Work mode stated in {stated_mode} of {n} postings: {_mix(Counter(known_mode), stated_mode)}",
            stated_mode, stated_mode, [scope_problem, tagging_problem], [])

    # ── Compensation ─────────────────────────────────────────────────────
    add("C", "compensation", "Pay disclosure",
        f"{salary.disclosed} of {n} postings ({pct(salary.disclosed, n)}) state pay; "
        f"{salary.predicted_excluded} more show only an Adzuna salary estimate (excluded)",
        n, salary.disclosed, [scope_problem], salary.posting_ids)
    if salary.disclosed >= SALARY_MIN_N and salary.median:
        cur = salary.currency
        add("C", "compensation", "Annual salary distribution",
            f"Median {format_money(salary.median, cur)}/yr; middle 50% {format_money(salary.p25, cur)}–"
            f"{format_money(salary.p75, cur)}; 90th percentile {format_money(salary.p90, cur)} "
            f"(from {salary.disclosed} postings that state pay, annualised, in {cur})",
            salary.disclosed, salary.disclosed, salary_problems(salary) + [scope_problem], salary.posting_ids)
    method_notes = salary_method_notes(salary)
    if method_notes and salary.disclosed:
        add("C", "compensation", "Salary normalisation",
            "; ".join(method_notes), salary.disclosed, salary.disclosed, [], salary.posting_ids)

    # ── Skills ───────────────────────────────────────────────────────────
    for skill in skills[:MAX_SKILL_FACTS]:
        add("S", "skills", f"Skill demand: {skill.skill}",
            f"{skill.skill}: requested in {skill.postings} of {n} postings ({pct(skill.postings, n)})",
            n, skill.postings, [scope_problem, tagging_problem], skill.posting_ids)

    return FactSheet(stats=stats, facts=facts)


def salary_problems(salary: SalaryStats) -> list[str]:
    problems = []
    if (salary.median and salary.p25 is not None and salary.p75 is not None
            and (salary.p75 - salary.p25) > salary.median):
        problems.append("very wide pay spread (IQR larger than the median)")
    rescaled = sum(salary.annualised_from.values())
    if salary.disclosed and rescaled / salary.disclosed > 1 / 3:
        problems.append(f"{rescaled} of {salary.disclosed} values re-scaled from non-annual pay")
    return problems


def salary_method_notes(salary: SalaryStats) -> list[str]:
    notes = []
    if salary.annualised_from:
        unit = {"hour": " hours", "day": " working days", "week": " weeks", "month": ""}
        parts = [
            f"per {period} ({count} posting{'s' if count != 1 else ''}, ×{PERIOD_FACTORS[period]:,}{unit.get(period, '')})"
            for period, count in sorted(salary.annualised_from.items(), key=lambda item: -item[1])
        ]
        notes.append(f"Pay stated {' or '.join(parts)} was annualised")
    if salary.outliers_excluded:
        notes.append(f"{salary.outliers_excluded} implausible values (more than 4x from the median) were excluded")
    if salary.fx:
        notes.append(f"Converted {salary.fx.base}→{salary.fx.quote} at {salary.fx.rate:.5g} ({salary.fx.source}, "
                     f"{salary.fx.as_of})")
    return notes


# ---------------------------------------------------------------------------
# Number traceability check
# ---------------------------------------------------------------------------

_NUMBER = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(%|lakhs?\b|lacs?\b|crores?\b|million\b|billion\b|mn\b|bn\b|cr\b|k\b|l\b|m\b)?",
    re.IGNORECASE,
)
_MULTIPLIERS = {
    "k": 1e3, "l": 1e5, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "cr": 1e7, "crore": 1e7,
    "crores": 1e7, "m": 1e6, "mn": 1e6, "million": 1e6, "bn": 1e9, "billion": 1e9,
}


def numbers_in(text: str) -> list[tuple[str, set[float]]]:
    """Each number token with its candidate values (as written, and scaled by any k/L/Cr/M suffix)."""
    found = []
    for match in _NUMBER.finditer(text or ""):
        raw = float(match.group(1).replace(",", ""))
        values = {raw}
        suffix = (match.group(2) or "").lower()
        if suffix in _MULTIPLIERS:
            values.add(raw * _MULTIPLIERS[suffix])
        found.append((match.group(0).strip(), values))
    return found


def allowed_numbers(texts: list[str]) -> set[float]:
    allowed: set[float] = set()
    for text in texts:
        for _, values in numbers_in(text):
            allowed |= values
    return allowed


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.01 * abs(b), 0.051)


def unsupported_numbers(text: str, allowed: set[float]) -> list[str]:
    """Number tokens in `text` that match nothing in `allowed` (within rounding tolerance)."""
    bad = []
    for token, values in numbers_in(text):
        if not any(_close(v, a) for v in values for a in allowed):
            bad.append(token)
    return bad
