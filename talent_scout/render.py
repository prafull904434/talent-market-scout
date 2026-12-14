"""Render a MarketBrief as Markdown a CSM can paste into a client email or doc."""

from __future__ import annotations

from .analytics.facts import HIGH_MIN_N, MEDIUM_MIN_N
from .schemas import MarketBrief

MAX_SOURCES_IN_MARKDOWN = 25


def _cell(text: object) -> str:
    return str(text if text is not None else "").replace("|", "\\|").replace("\n", " ")


def render_markdown(brief: MarketBrief) -> str:
    req, notes = brief.request, brief.run_notes
    out: list[str] = []
    out.append(f"# Talent market brief: {req.role or 'Unknown role'} · {req.location}")
    out.append(
        f"*Request: \"{req.raw_text}\"* · Generated {notes.generated_at:%Y-%m-%d %H:%M} UTC · "
        f"{notes.postings_analysed} postings analysed · Source: {brief.data_source}"
    )
    out.append("")
    if brief.status == "insufficient_data":
        out += ["> **No brief could be produced.**", f"> {brief.summary}", ""]
        out += _run_notes(brief)
        return "\n".join(out)
    if brief.status == "fallback":
        out += ["> Note: the narrative below was assembled from the facts by template because the "
                "language model's output failed validation. All numbers are still computed from the postings.", ""]

    if brief.hiring_outlook:
        out += [f"> **Hiring outlook: {brief.hiring_outlook.rating}** — {brief.hiring_outlook.reason}", ""]
    out += ["## Summary", brief.summary, ""]

    out += ["## Key insights", "", "| # | Insight | Confidence | Postings | Evidence |", "|---|---|---|---|---|"]
    for i, insight in enumerate(brief.insights, 1):
        out.append(f"| {i} | {_cell(insight.statement)} | {insight.confidence} | {insight.postings:,} | "
                   f"{', '.join(insight.fact_ids)} |")
    out.append("")

    if rec := brief.recommendations:
        out.append("## Recommendations")
        out.append(f"- **Job title:** {rec.job_title} — {rec.job_title_rationale}")
        if rec.salary_band:
            band = rec.salary_band
            out.append(f"- **Salary band:** {band.display} ({band.basis}; {band.confidence} confidence) — "
                       f"{rec.salary_band_rationale}")
        else:
            out.append(f"- **Salary band:** not recommended — {rec.salary_band_rationale}")
        if rec.lead_skills:
            skills = ", ".join(f"{s.skill} ({round(100 * s.share)}%)" for s in rec.lead_skills)
            out.append(f"- **Lead the job description with:** {skills}")
        out.append("")

    out += _market_data(brief)
    out += _run_notes(brief)
    out += _sources(brief)
    out += [
        "---",
        f"*Confidence tags:* **High** = at least {HIGH_MIN_N} postings behind the number and consistent evidence; "
        f"**Medium** = {MEDIUM_MIN_N}–{HIGH_MIN_N - 1} postings, or a caveat (wide pay spread, widened location, "
        f"fallback tagging); **Low** = fewer than {MEDIUM_MIN_N} postings, directional only. "
        "Every number above is quoted from the numbered facts, which are computed from the listed postings.",
    ]
    return "\n".join(out)


def _market_data(brief: MarketBrief) -> list[str]:
    out = ["## Market data"]
    titles = {"demand": "Demand & volume", "compensation": "Compensation", "skills": "Skills"}
    for dimension, heading in titles.items():
        facts = [f for f in brief.facts if f.dimension == dimension]
        if not facts:
            continue
        out += [f"### {heading}", "", "| Fact | Detail | Confidence | n |", "|---|---|---|---|"]
        for f in facts:
            out.append(f"| {f.id} | {_cell(f.display)} | {f.confidence} | {f.sample_size:,} |")
        out.append("")
    stats = brief.market_data
    if stats and stats.top_employers:
        out += ["### Top hiring employers", "", "| Employer | Postings | Share |", "|---|---|---|"]
        out += [f"| {_cell(e.employer)} | {e.postings} | {round(100 * e.share)}% |" for e in stats.top_employers]
        out.append("")
    return out


def _run_notes(brief: MarketBrief) -> list[str]:
    notes = brief.run_notes
    out = ["## Run notes"]
    out.append("**Questions asked**")
    if notes.questions_asked:
        out += [f"- (round {qa.round}) {qa.question} → *{qa.answer}*" for qa in notes.questions_asked]
    else:
        out.append("- None: the request was clear enough to search directly.")
    if notes.plan:
        out += ["", f"**Search plan:** {notes.plan.describe()}"]
    if notes.plan_review:
        out.append("**Plan review:** " + " / ".join(notes.plan_review))
    d = notes.dedupe
    out += ["", f"**Postings:** {d.fetched} fetched → {d.fetched - d.near_duplicates} after removing "
                f"{d.near_duplicates} near-duplicates → {d.candidates} passed the title pre-filter → "
                f"{notes.postings_analysed} judged relevant and analysed. Data window: {notes.data_window}."]
    if notes.broadening:
        out.append("**Broadening:** " + " / ".join(f"retry {b.level}: {'; '.join(b.changes)}" for b in notes.broadening))
    else:
        out.append("**Broadening:** not needed.")
    if notes.searches:
        out += ["", "| Round | Title searched | Location | Page | Ads | New | Adzuna total | Status |",
                "|---|---|---|---|---|---|---|---|"]
        for s in notes.searches:
            status = f"failed: {s.error}" if s.error else ("cached" if s.cached else "ok")
            total = f"{s.market_total:,}" if s.market_total is not None else ""
            out.append(f"| {s.fetch_round + 1} | {_cell(s.title)}{' (+desc)' if s.full_text else ''} | "
                       f"{_cell(s.location or 'whole country')} | {s.page} | {s.returned} | {s.new_unique} | "
                       f"{total} | {_cell(status)} |")
    if notes.assumptions:
        out += ["", "**Assumptions**"] + [f"- {a}" for a in notes.assumptions]
    if notes.warnings:
        out += ["", "**Warnings**"] + [f"- {w}" for w in notes.warnings]
    out += ["", "**Models:** " + ", ".join(f"{k}: `{v}`" for k, v in notes.models.items()), ""]
    return out


def _sources(brief: MarketBrief) -> list[str]:
    if not brief.sources:
        return []
    shown = brief.sources[:MAX_SOURCES_IN_MARKDOWN]
    out = [f"## Sources ({len(brief.sources)} postings; first {len(shown)} shown, all in brief.json)", "",
           "| Posted | Title | Employer | Location | Pay (as advertised) |", "|---|---|---|---|---|"]
    for s in shown:
        title = f"[{_cell(s.title)}]({s.url})" if s.url else _cell(s.title)
        posted = f"{s.created:%Y-%m-%d}" if s.created else ""
        out.append(f"| {posted} | {title} | {_cell(s.company)} | {_cell(s.location)} | {_cell(s.pay or '—')} |")
    out += ["", "Jobs data from [Adzuna](https://www.adzuna.com) via the Adzuna API.", ""]
    return out
