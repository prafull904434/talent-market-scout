"""Posting hygiene: near-duplicate removal, keyword pre-filter, employer/title/recency stats.

Adzuna aggregates many job boards, so the same vacancy often appears under
several ids (reposts, agency copies). Ids are already unique per fetch; here we
also collapse adverts with the same normalised title, employer and location,
keeping the newest copy.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from datetime import UTC, datetime

from ..schemas import EmployerStat, Posting, RecencyStats, SearchPlan, TitleStat

_PUNCT = re.compile(r"[^\w\s+#/&]")
_SPACES = re.compile(r"\s+")
_COMPANY_SUFFIX = re.compile(
    r"\b(private|pvt|limited|ltd|llp|llc|inc|incorporated|corp|corporation|co|company|plc|gmbh|ag|sa|bv|pty)\b\.?",
    re.IGNORECASE,
)
_UNKNOWN_EMPLOYERS = {"", "unknown", "confidential", "not disclosed", "n/a", "na", "company confidential"}
_SENIORITY_WORDS = re.compile(
    r"\b(senior|sr|junior|jr|lead|principal|staff|associate|trainee|intern|entry level|graduate|"
    r"mid level|mid|head of|chief|i{1,3}|iv|level \d|l\d)\b",
    re.IGNORECASE,
)
_TITLE_NOISE = re.compile(r"\s*[\(\[].*?[\)\]]|\s+[-–|@].*$")


def normalise_text(text: str | None) -> str:
    return _SPACES.sub(" ", _PUNCT.sub(" ", (text or "").lower())).strip()


def normalise_company(name: str | None) -> str:
    return normalise_text(_COMPANY_SUFFIX.sub(" ", name or ""))


def core_title(title: str) -> str:
    """Title without seniority, brackets or trailing location/department: 'Sr. Data Analyst - Pune' -> 'data analyst'."""
    text = _TITLE_NOISE.sub("", title or "")
    text = _SENIORITY_WORDS.sub(" ", normalise_text(text))
    return _SPACES.sub(" ", text).strip()


def dedupe(postings: list[Posting]) -> tuple[list[Posting], int]:
    """Collapse near-duplicates; returns (unique postings, number removed)."""
    groups: dict[tuple[str, str, str], list[Posting]] = defaultdict(list)
    for posting in postings:
        employer = normalise_company(posting.company)
        if employer in _UNKNOWN_EMPLOYERS:
            employer = "desc:" + normalise_text(posting.description)[:120]
        key = (normalise_text(posting.title), employer, normalise_text(posting.location))
        groups[key].append(posting)
    epoch = datetime.min.replace(tzinfo=UTC)
    unique = [max(group, key=lambda p: p.created or epoch) for group in groups.values()]
    unique.sort(key=lambda p: p.created or epoch, reverse=True)
    return unique, len(postings) - len(unique)


def passes_prefilter(posting: Posting, plan: SearchPlan) -> bool:
    """Cheap, lenient title check; the LLM makes the real relevance call later."""
    title = normalise_text(posting.title)
    if any(re.search(rf"\b{re.escape(k)}", title) for k in plan.exclude_keywords if k):
        return False
    keywords = plan.relevance_keywords or [w for v in plan.title_variants for w in normalise_text(v).split()]
    return any(re.search(rf"\b{re.escape(k)}", title) for k in keywords if k)


def employer_stats(postings: list[Posting], top_n: int = 8) -> tuple[list[EmployerStat], int]:
    """Top employers by postings (variants of the same name merged) and the distinct-employer count."""
    counts: Counter[str] = Counter()
    names: dict[str, Counter[str]] = defaultdict(Counter)
    for posting in postings:
        key = normalise_company(posting.company)
        if key in _UNKNOWN_EMPLOYERS:
            continue
        counts[key] += 1
        names[key][posting.company or key] += 1
    total = len(postings) or 1
    top = [
        EmployerStat(employer=names[key].most_common(1)[0][0], postings=n, share=n / total)
        for key, n in counts.most_common(top_n)
    ]
    return top, len(counts)


def title_stats(postings: list[Posting], top_n: int = 5) -> list[TitleStat]:
    counts: Counter[str] = Counter()
    display: dict[str, Counter[str]] = defaultdict(Counter)
    for posting in postings:
        key = core_title(posting.title)
        if not key:
            continue
        counts[key] += 1
        display[key][key.title()] += 1
    total = len(postings) or 1
    return [
        TitleStat(title=display[key].most_common(1)[0][0], postings=n, share=n / total)
        for key, n in counts.most_common(top_n)
    ]


def recency_stats(postings: list[Posting], now: datetime) -> RecencyStats:
    dated = [p.created for p in postings if p.created]
    if not dated:
        return RecencyStats()
    ages = [max((now - created).total_seconds() / 86400, 0.0) for created in dated]
    return RecencyStats(
        median_age_days=round(statistics.median(ages), 1),
        last_7_days=sum(1 for a in ages if a <= 7),
        last_30_days=sum(1 for a in ages if a <= 30),
        newest=max(dated),
        oldest=min(dated),
    )
