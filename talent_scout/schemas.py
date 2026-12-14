"""Typed data model for the agent.

Three families of models live here:

1. Domain objects held in graph state (HiringRequest, SearchPlan, Posting, ...).
2. LLM I/O schemas used with structured output (RequestInterpretation, PlanDraft,
   BatchTags, BriefDraft). Their field descriptions are part of the prompt: the
   model sees them through the JSON schema.
3. The deliverable, MarketBrief, serialised to JSON and rendered to Markdown.

LLM-facing schemas use lenient "after" validators that trim or clean values
instead of rejecting them, so a slightly long list never costs a retry.
"""

from __future__ import annotations

import html
import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------

# Adzuna markets (from the API's swagger spec) -> (country name, local currency)
ADZUNA_COUNTRIES: dict[str, tuple[str, str]] = {
    "at": ("Austria", "EUR"),
    "au": ("Australia", "AUD"),
    "be": ("Belgium", "EUR"),
    "br": ("Brazil", "BRL"),
    "ca": ("Canada", "CAD"),
    "ch": ("Switzerland", "CHF"),
    "de": ("Germany", "EUR"),
    "es": ("Spain", "EUR"),
    "fr": ("France", "EUR"),
    "gb": ("United Kingdom", "GBP"),
    "in": ("India", "INR"),
    "it": ("Italy", "EUR"),
    "mx": ("Mexico", "MXN"),
    "nl": ("Netherlands", "EUR"),
    "nz": ("New Zealand", "NZD"),
    "pl": ("Poland", "PLN"),
    "sg": ("Singapore", "SGD"),
    "us": ("United States", "USD"),
    "za": ("South Africa", "ZAR"),
}
SUPPORTED_CURRENCIES = sorted({cur for _, cur in ADZUNA_COUNTRIES.values()})

Seniority = Literal["intern", "junior", "mid", "senior", "lead", "unknown"]
WorkMode = Literal["remote", "hybrid", "onsite", "unknown"]
LocationScope = Literal["city", "region", "country"]
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
Dimension = Literal["demand", "compensation", "skills"]
PayPeriod = Literal["hour", "day", "week", "month", "year", "unknown"]

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def clean_text(value: Any) -> str:
    """Strip HTML tags/entities and collapse whitespace (Adzuna titles carry <strong> tags)."""
    if value is None:
        return ""
    text = html.unescape(_TAG_RE.sub(" ", str(value)))
    return _WS_RE.sub(" ", text).strip()


def _dedupe_strings(values: list[str], limit: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in values:
        item = clean_text(raw)
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            out.append(item)
    return out[:limit]


# ---------------------------------------------------------------------------
# 1. Intake & clarification
# ---------------------------------------------------------------------------


class ClarifyingQuestion(BaseModel):
    """One targeted question shown to the user during the clarification pause."""

    field: Literal["role", "location", "country", "seniority", "work_mode", "currency", "other"] = Field(
        description="Which part of the request this question resolves."
    )
    question: str = Field(description="One short, specific question answerable in a few words.")
    options: list[str] = Field(
        default_factory=list,
        description="2-4 likely answers to offer as quick choices (the user may also type their own).",
    )

    @field_validator("options")
    @classmethod
    def _trim_options(cls, v: list[str]) -> list[str]:
        return _dedupe_strings(v, 5)


class RequestInterpretation(BaseModel):
    """LLM output of the intake step: the request mapped to a job-board search target."""

    role: str | None = Field(
        description="Job title as employers write it in ads, e.g. 'Data Analyst', 'Civil Engineer'. "
        "No seniority words. Null only if the request names no role at all."
    )
    role_is_ambiguous: bool = Field(
        description="True if the title spans different professions (e.g. 'Engineer', 'Consultant', 'Associate')."
    )
    location: str | None = Field(
        description="Place name as a job board understands it, e.g. 'Bangalore', 'Austin', 'Texas'. "
        "Null for a whole-country or fully remote search, or if no location was given."
    )
    location_scope: LocationScope | None = Field(
        description="Granularity of `location`: city, region (state/province) or country."
    )
    location_is_ambiguous: bool = Field(
        description="True if the location could mean different search areas (e.g. 'Texas' - whole state or one "
        "city? 'Cambridge' - UK or US?) or no location was given."
    )
    country_code: str | None = Field(
        description="Lowercase two-letter Adzuna market code for the location, e.g. 'in', 'us', 'gb'."
    )
    broader_location: str | None = Field(
        description="The next level up to widen to if postings are scarce: the state/region for a city "
        "(e.g. 'Karnataka' for Bangalore). Null if the location is already a region or country."
    )
    seniority: Literal["intern", "junior", "mid", "senior", "lead"] | None = Field(
        description="Only if the request states a level. Null means all levels."
    )
    work_mode: Literal["remote", "hybrid", "onsite"] | None = Field(
        description="Only if the request states it. Null means any work mode."
    )
    currency: str | None = Field(
        description="ISO 4217 code only if the user explicitly asked for a currency (e.g. 'USD')."
    )
    questions: list[ClarifyingQuestion] = Field(
        default_factory=list,
        description="0-3 questions to ask before searching, most important first. Empty if the request is "
        "clear enough to search.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Interpretations made without asking, e.g. \"Read 'Bangalore' as Bengaluru, Karnataka, India\".",
    )

    @field_validator("questions")
    @classmethod
    def _max_three(cls, v: list[ClarifyingQuestion]) -> list[ClarifyingQuestion]:
        return v[:3]

    @field_validator("country_code")
    @classmethod
    def _lower(cls, v: str | None) -> str | None:
        return v.strip().lower() if v else v

    @field_validator("currency")
    @classmethod
    def _upper(cls, v: str | None) -> str | None:
        return v.strip().upper() if v else v


class QA(BaseModel):
    """One clarification exchange, kept verbatim for the run notes."""

    round: int
    field: str
    question: str
    answer: str


class HiringRequest(BaseModel):
    """The canonical, validated request the rest of the graph works from."""

    raw_text: str
    role: str | None = None
    location: str | None = None
    location_scope: LocationScope | None = None
    country_code: str | None = None
    broader_location: str | None = None
    seniority: str | None = None  # None = all levels
    work_mode: str | None = None  # None = any
    currency: str = "USD"
    currency_source: Literal["request", "preference", "local"] = "local"
    assumptions: list[str] = Field(default_factory=list)

    @property
    def country_name(self) -> str:
        return ADZUNA_COUNTRIES.get(self.country_code or "", ("Unknown", ""))[0]

    @property
    def local_currency(self) -> str:
        return ADZUNA_COUNTRIES.get(self.country_code or "", ("", "USD"))[1]

    @property
    def location_label(self) -> str:
        if self.location and self.country_code:
            return f"{self.location}, {self.country_name}"
        return self.location or self.country_name


# ---------------------------------------------------------------------------
# 2. Planning
# ---------------------------------------------------------------------------


class PlanDraft(BaseModel):
    """LLM output of the planning step."""

    title_variants: list[str] = Field(
        description="2-4 short job-title phrasings employers in this market use for the role, most common first. "
        "Each is matched against ad titles."
    )
    relevance_keywords: list[str] = Field(
        description="Lowercase words or stems; a posting title must contain at least one to pass the cheap "
        "pre-filter. Be generous - a later step reads every posting."
    )
    exclude_keywords: list[str] = Field(
        default_factory=list,
        description="Lowercase words that mark a different job despite matching, e.g. 'entry' (data entry) "
        "for Data Analyst. Leave empty if unsure.",
    )
    location_aliases: list[str] = Field(
        default_factory=list,
        description="Other names or spellings job ads use for the same place, e.g. 'Bengaluru' for Bangalore "
        "or 'Gurugram' for Gurgaon. Never a different or wider place. Empty when there are none.",
    )
    distance_km: int | None = Field(
        description="Search radius for a city: 25-40 for large metros, 15-25 for smaller cities. Null for "
        "region or country scope."
    )
    max_days_old: int = Field(description="Oldest posting age in days: 30 by default, 60 for niche roles.")
    target_postings: int = Field(description="How many distinct postings to aim for: 100-250.")
    rationale: str = Field(description="One sentence explaining the title variants chosen.")

    @field_validator("title_variants")
    @classmethod
    def _variants(cls, v: list[str]) -> list[str]:
        return _dedupe_strings(v, 4)

    @field_validator("location_aliases")
    @classmethod
    def _aliases(cls, v: list[str]) -> list[str]:
        return _dedupe_strings(v, 3)

    @field_validator("relevance_keywords", "exclude_keywords")
    @classmethod
    def _keywords(cls, v: list[str]) -> list[str]:
        return [k.lower() for k in _dedupe_strings(v, 15)]


class SearchPlan(BaseModel):
    """The search the agent executes. Created by the planner, edited by the user or by broadening."""

    country_code: str
    title_variants: list[str]
    relevance_keywords: list[str]
    exclude_keywords: list[str] = Field(default_factory=list)
    location: str | None  # Adzuna `where`; None = whole country
    location_aliases: list[str] = Field(default_factory=list)  # other spellings of the same place
    location_scope: LocationScope
    distance_km: int | None = None
    max_days_old: int = 30
    target_postings: int = 150
    full_text: bool = False  # False = titles only (precise); True = titles + descriptions (broader)
    broaden_level: int = 0
    rationale: str = ""

    def describe(self) -> str:
        where = " / ".join([self.location, *self.location_aliases]) if self.location else "whole country"
        radius = f" (+{self.distance_km} km)" if self.distance_km and self.location_scope == "city" else ""
        mode = "titles + descriptions" if self.full_text else "titles only"
        return (
            f"{', '.join(self.title_variants)} | {where}{radius}, {self.country_code.upper()} | "
            f"last {self.max_days_old} days | {mode} | target {self.target_postings}"
        )


class BroadenStep(BaseModel):
    level: int
    changes: list[str]


# ---------------------------------------------------------------------------
# 3. Gathering
# ---------------------------------------------------------------------------


class Posting(BaseModel):
    """One Adzuna advert, cleaned. `query`/`fetch_round` record how it was found."""

    id: str
    title: str
    company: str | None = None
    location: str | None = None
    area: list[str] = Field(default_factory=list)
    description: str = ""
    created: datetime | None = None
    url: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    contract_time: str | None = None
    contract_type: str | None = None
    category: str | None = None
    query: str = ""
    fetch_round: int = 0

    @property
    def discloses_pay(self) -> bool:
        has_value = bool(self.salary_min) or bool(self.salary_max)
        return has_value and not self.salary_is_predicted

    @classmethod
    def from_adzuna(cls, raw: dict[str, Any], *, query: str, fetch_round: int) -> Posting | None:
        """Parse one result defensively; returns None for unusable records (no id/title)."""
        job_id = str(raw.get("id") or "").strip()
        title = clean_text(raw.get("title"))
        if not job_id or not title:
            return None
        company = clean_text((raw.get("company") or {}).get("display_name")) or None
        loc = raw.get("location") or {}
        created = None
        if raw.get("created"):
            try:
                created = datetime.fromisoformat(str(raw["created"]).replace("Z", "+00:00"))
            except ValueError:
                created = None
        return cls(
            id=job_id,
            title=title,
            company=company,
            location=clean_text(loc.get("display_name")) or None,
            area=[clean_text(a) for a in (loc.get("area") or []) if a],
            description=clean_text(raw.get("description"))[:700],
            created=created,
            url=raw.get("redirect_url"),
            salary_min=_to_float(raw.get("salary_min")),
            salary_max=_to_float(raw.get("salary_max")),
            salary_is_predicted=str(raw.get("salary_is_predicted", "0")).strip().lower() in ("1", "true"),
            contract_time=raw.get("contract_time"),
            contract_type=raw.get("contract_type"),
            category=(raw.get("category") or {}).get("label"),
            query=query,
            fetch_round=fetch_round,
        )


def _to_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


class SearchCall(BaseModel):
    """Audit record of one Adzuna request made by the search tool."""

    fetch_round: int
    title: str
    location: str | None
    page: int
    full_text: bool
    max_days_old: int
    distance_km: int | None
    returned: int = 0
    new_unique: int = 0
    market_total: int | None = None  # Adzuna `count` for this query
    error: str | None = None
    cached: bool = False


class DedupeReport(BaseModel):
    fetched: int = 0  # unique Adzuna ids
    near_duplicates: int = 0  # same title + employer + location (reposts / multi-board copies)
    prefilter_rejected: int = 0  # titles without any relevance keyword or with an exclude keyword
    capped: int = 0  # dropped because of max_postings_analysed
    candidates: int = 0


class CoverageCheck(BaseModel):
    """Result of one 'Enough postings?' decision."""

    fetch_round: int
    candidates: int
    analysed: int
    relevant: int
    threshold: int
    enough: bool
    searches_failed: int = 0
    searches_made: int = 0


# ---------------------------------------------------------------------------
# 4. Per-posting analysis
# ---------------------------------------------------------------------------


class PostingTags(BaseModel):
    """LLM tags for one posting."""

    posting_id: str = Field(description="The id exactly as given in the input.")
    relevant: bool = Field(
        description="True if the ad is for the target role or a direct synonym; false for different jobs "
        "sharing words, courses/training offers, or spam."
    )
    seniority: Seniority = Field(
        description="intern; junior (0-2 yrs); mid (2-5 yrs); senior (5+ yrs); lead (lead/principal/head of "
        "the function); unknown if not stated."
    )
    work_mode: WorkMode = Field(description="remote / hybrid / onsite only if the ad says so, else unknown.")
    skills: list[str] = Field(
        default_factory=list,
        description="Up to 12 skills, tools, certifications or qualifications the ad asks for, using canonical "
        "names (PostgreSQL not Postgres, Power BI not PowerBI). Only what is written in the text.",
    )
    pay_period: PayPeriod = Field(
        description="Pay period if the snippet states pay with a period (per hour, per month, LPA, per annum), "
        "else unknown."
    )

    @field_validator("skills")
    @classmethod
    def _skills(cls, v: list[str]) -> list[str]:
        return _dedupe_strings(v, 15)


class BatchTags(BaseModel):
    """LLM output for one batch of postings."""

    postings: list[PostingTags] = Field(description="Exactly one entry per input posting, same order.")


class PostingExtraction(PostingTags):
    """PostingTags as stored in state, with provenance."""

    source: Literal["llm", "lexicon_fallback"] = "llm"


# ---------------------------------------------------------------------------
# 5. Market statistics & facts (computed in code, never by the LLM)
# ---------------------------------------------------------------------------


class FxRate(BaseModel):
    base: str
    quote: str
    rate: float
    as_of: str
    source: str


class SalaryStats(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    analysed: int  # relevant postings
    disclosed: int  # postings with employer-stated pay (Adzuna estimates excluded)
    predicted_excluded: int
    outliers_excluded: int = 0
    p25: float | None = None
    median: float | None = None
    p75: float | None = None
    p90: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    annualised_from: dict[str, int] = Field(default_factory=dict)  # e.g. {"month": 4, "hour": 2}
    fx: FxRate | None = None
    posting_ids: list[str] = Field(default_factory=list)

    @property
    def disclosure_share(self) -> float:
        return self.disclosed / self.analysed if self.analysed else 0.0


class SkillStat(BaseModel):
    skill: str
    postings: int
    share: float
    variants: list[str] = Field(default_factory=list)
    posting_ids: list[str] = Field(default_factory=list)


class EmployerStat(BaseModel):
    employer: str
    postings: int
    share: float


class TitleStat(BaseModel):
    title: str
    postings: int
    share: float


class RecencyStats(BaseModel):
    median_age_days: float | None = None
    last_7_days: int = 0
    last_30_days: int = 0
    newest: datetime | None = None
    oldest: datetime | None = None


class MarketStats(BaseModel):
    analysed: int
    market_total: int | None = None
    market_total_query: str | None = None
    recency: RecencyStats
    distinct_employers: int
    top_employers: list[EmployerStat]
    top_titles: list[TitleStat]
    seniority_mix: dict[str, int]
    work_mode_mix: dict[str, int]
    salary: SalaryStats
    skills: list[SkillStat]
    lexicon_fallback_share: float = 0.0


class Fact(BaseModel):
    """One numbered, citable piece of evidence. The brief may only quote numbers that appear here."""

    id: str
    dimension: Dimension
    label: str
    display: str  # human-readable statement containing the numbers the LLM may quote
    sample_size: int  # postings in the denominator
    support: int  # postings directly behind the number (numerator)
    confidence: Confidence
    confidence_reason: str
    posting_ids: list[str] = Field(default_factory=list)


class FactSheet(BaseModel):
    stats: MarketStats
    facts: list[Fact]

    def by_id(self) -> dict[str, Fact]:
        return {f.id: f for f in self.facts}


# ---------------------------------------------------------------------------
# 6. Brief: LLM draft -> validated MarketBrief
# ---------------------------------------------------------------------------


class InsightDraft(BaseModel):
    dimension: Dimension
    statement: str = Field(
        description="One specific finding in one or two sentences, quoting numbers exactly as written in the "
        "cited facts' display text."
    )
    fact_ids: list[str] = Field(description="IDs of the 1-3 facts this statement relies on.")


class BriefDraft(BaseModel):
    """LLM output of the brief-writing step. Numbers and confidence are attached by code afterwards."""

    summary: str = Field(description="2-3 sentences on the market for this role and location, for a client.")
    insights: list[InsightDraft] = Field(description="4-7 insights covering demand, compensation and skills.")
    recommended_title: str = Field(description="Job title to advertise under.")
    title_rationale: str = Field(description="One sentence, citing the title evidence.")
    salary_band: Literal["middle_50", "upper_half", "premium", "none"] = Field(
        description="middle_50 = P25-P75 (standard offer); upper_half = P50-P75 (competitive market); "
        "premium = P75-P90 (hard to fill); none if there is no salary fact."
    )
    salary_band_rationale: str = Field(description="One sentence on why this band.")
    lead_skills: list[str] = Field(description="3-6 skills to lead the job description with, named exactly as in the skill facts.")
    hiring_outlook: Outlook
    outlook_reason: str = Field(description="One line explaining the outlook, citing at least one number from the facts.")


class Insight(BaseModel):
    dimension: Dimension
    statement: str
    confidence: Confidence
    postings: int = Field(description="Postings the insight is based on (the sample behind its numbers).")
    fact_ids: list[str]
    example_posting_ids: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    low: float
    high: float
    currency: str
    period: Literal["year"] = "year"
    basis: str
    confidence: Confidence
    display: str


class SkillRecommendation(BaseModel):
    skill: str
    postings: int
    share: float


class Recommendations(BaseModel):
    job_title: str
    job_title_rationale: str
    salary_band: SalaryBand | None
    salary_band_rationale: str
    lead_skills: list[SkillRecommendation]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_asked: list[QA]
    plan: SearchPlan | None
    plan_review: list[str]
    searches: list[SearchCall]
    broadening: list[BroadenStep]
    coverage: list[CoverageCheck]
    dedupe: DedupeReport
    postings_analysed: int
    data_window: str
    assumptions: list[str]
    warnings: list[str]
    models: dict[str, str]
    generated_at: datetime


class SourcePosting(BaseModel):
    id: str
    title: str
    company: str | None
    location: str | None
    created: datetime | None
    pay: str | None
    url: str | None


class BriefRequest(BaseModel):
    raw_text: str
    role: str | None
    location: str
    country: str
    seniority: str
    work_mode: str
    currency: str


class MarketBrief(BaseModel):
    """The deliverable: JSON-serialisable, every number traceable to `facts` and `sources`."""

    request: BriefRequest
    summary: str
    hiring_outlook: HiringOutlook | None
    insights: list[Insight]
    recommendations: Recommendations | None
    market_data: MarketStats | None
    facts: list[Fact]
    run_notes: RunNotes
    sources: list[SourcePosting]
    status: Literal["complete", "insufficient_data", "fallback"] = "complete"
    data_source: str = "The Adzuna API (https://www.adzuna.com)"


class RunNote(BaseModel):
    kind: Literal["assumption", "warning"]
    source: str
    text: str


# Every model above may be stored in a checkpoint; state.py registers them with the serializer.
CHECKPOINT_MODELS: tuple[type[BaseModel], ...] = tuple(
    obj
    for obj in list(globals().values())
    if isinstance(obj, type) and issubclass(obj, BaseModel) and obj.__module__ == __name__
)
