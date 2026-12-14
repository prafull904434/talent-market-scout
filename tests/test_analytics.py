"""Unit tests for the deterministic layer: salary, skills, dedupe, confidence, number tracing."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from talent_scout.analytics.facts import allowed_numbers, grade, unsupported_numbers
from talent_scout.analytics.postings import core_title, dedupe, employer_stats, passes_prefilter
from talent_scout.analytics.salary import FxProvider, detect_period, format_money, salary_stats, stated_period
from talent_scout.analytics.skills import canonical_skill, count_skills, lexicon_skills
from talent_scout.schemas import Posting, PostingExtraction, SearchPlan

NOW = datetime(2026, 12, 13, tzinfo=UTC)


def posting(i: int, **kw) -> Posting:
    base = dict(id=str(i), title="Data Analyst", company=f"Co {i}", location="Bangalore",
                created=NOW - timedelta(days=i % 20), description="")
    return Posting(**{**base, **kw})


def tags(pid: str, skills: list[str], **kw) -> PostingExtraction:
    return PostingExtraction(posting_id=pid, relevant=True, seniority="unknown", work_mode="unknown",
                             skills=skills, pay_period=kw.get("pay_period", "unknown"))


# ── salary ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("value,currency,text,llm,expected", [
    (850_000, "INR", None, None, "year"),        # plausible annual INR
    (45_000, "INR", None, None, "month"),        # below the annual band -> monthly
    (45_000, "INR", "month", None, "month"),
    (600_000, "INR", "month", None, "year"),     # already annualised by Adzuna: don't scale twice
    (32, "USD", None, None, "hour"),
    (32, "USD", None, "hour", "hour"),
    (120_000, "USD", "hour", None, "year"),
    (550, "GBP", None, None, "day"),             # UK contractor day rate
    (4_000, "USD", None, None, "month"),
])
def test_detect_period(value, currency, text, llm, expected):
    assert detect_period(value, currency, text, llm)[0] == expected


@pytest.mark.parametrize("text,expected", [
    ("Salary: Rs 40,000 - 60,000 per month.", "month"),
    ("Pay $25/hr plus benefits", "hour"),
    ("CTC 6-8 LPA", "year"),
    ("£450 per day outside IR35", "day"),
    ("Prepare monthly reports for leadership", None),   # 'monthly' without a pay figure
    ("$30/hour or $60,000 per year", None),              # contradictory -> undecided
    ("", None),
])
def test_stated_period(text, expected):
    assert stated_period(text) == expected


def test_salary_stats_excludes_predicted_annualises_and_drops_outliers():
    postings = [posting(i, salary_min=600_000 + i * 10_000, salary_max=800_000 + i * 10_000) for i in range(10)]
    postings.append(posting(20, salary_min=50_000, salary_max=50_000, description="Rs 50,000 per month"))
    postings.append(posting(21, salary_min=700_000, salary_max=700_000, salary_is_predicted=True))  # estimate
    postings.append(posting(22, salary_min=99_000_000, salary_max=99_000_000))  # typo outlier
    postings.append(posting(23))  # no pay
    stats = salary_stats(postings, {}, "INR", "INR", FxProvider(live=False))
    assert stats.analysed == 14
    assert stats.predicted_excluded == 1
    assert stats.outliers_excluded == 1
    assert stats.disclosed == 11                     # 10 annual + 1 monthly
    assert stats.annualised_from == {"month": 1}
    assert stats.p25 <= stats.median <= stats.p75 <= stats.p90
    assert 600_000 < stats.median < 900_000
    assert "21" not in stats.posting_ids and "22" not in stats.posting_ids


def test_salary_stats_converts_currency_with_static_fallback():
    postings = [posting(i, salary_min=924_200, salary_max=924_200) for i in range(5)]
    stats = salary_stats(postings, {}, "INR", "USD", FxProvider(live=False))
    assert stats.currency == "USD" and stats.fx is not None
    assert stats.median == pytest.approx(10_000, rel=0.01)


def test_format_money():
    assert format_money(850_000, "INR") == "₹8.5 L"
    assert format_money(12_500_000, "INR") == "₹1.25 Cr"
    assert format_money(95_000, "USD") == "$95k"
    assert format_money(4_250, "GBP") == "£4.2k"


# ── skills ────────────────────────────────────────────────────────────────────


def test_skill_variants_merge_and_count_once_per_posting():
    extractions = {
        "1": tags("1", ["Postgres", "PostgreSQL", "Power BI"]),   # same skill twice in one ad
        "2": tags("2", ["PostgreSQL", "PowerBI", "advanced Excel skills"]),
        "3": tags("3", ["postgres", "MS Excel", "k8s"]),
    }
    stats = {s.skill: s for s in count_skills(extractions, ["1", "2", "3"])}
    assert stats["PostgreSQL"].postings == 3
    assert stats["Power BI"].postings == 2
    assert stats["Excel"].postings == 2
    assert stats["Kubernetes"].postings == 1
    assert set(stats["PostgreSQL"].variants) == {"Postgres", "PostgreSQL", "postgres"}


def test_unknown_skills_merge_by_compact_form():
    key_a, _ = canonical_skill("Looker-ML")
    key_b, _ = canonical_skill("looker ml")
    assert key_a == key_b


def test_lexicon_fallback_finds_canonical_skills():
    found = lexicon_skills("Must know SQL, Power-BI and MS Excel; React is a plus. You will excel at reporting.")
    assert {"SQL", "Power BI", "Excel", "React"} <= set(found)


# ── postings ──────────────────────────────────────────────────────────────────


def test_dedupe_collapses_reposts_and_keeps_newest():
    a = posting(1, company="Acme Pvt Ltd", created=NOW - timedelta(days=5))
    b = posting(2, company="ACME Private Limited", created=NOW - timedelta(days=1))  # same job, new id
    c = posting(3, title="Senior Data Analyst", company="Acme")
    unique, removed = dedupe([a, b, c])
    assert removed == 1
    assert {p.id for p in unique} == {"2", "3"}


def test_prefilter_uses_keywords_and_exclusions():
    plan = SearchPlan(country_code="in", title_variants=["Data Analyst"], relevance_keywords=["analyst"],
                      exclude_keywords=["entry"], location="Bangalore", location_scope="city")
    assert passes_prefilter(posting(1, title="Sr. Data Analysts"), plan)
    assert not passes_prefilter(posting(2, title="Data Entry Analyst"), plan)
    assert not passes_prefilter(posting(3, title="Software Engineer"), plan)


def test_employer_names_are_normalised():
    top, distinct = employer_stats([posting(1, company="Infosys Ltd"), posting(2, company="Infosys Limited"),
                                    posting(3, company="Confidential"), posting(4, company="TCS")])
    assert distinct == 2 and top[0].postings == 2


def test_core_title_strips_seniority_and_suffixes():
    assert core_title("Sr. Data Analyst - Bangalore (Hybrid)") == "data analyst"
    assert core_title("Data Analyst II") == "data analyst"


# ── confidence and number tracing ─────────────────────────────────────────────


def test_confidence_thresholds():
    assert grade(120)[0] == "High"
    assert grade(120, ["wide spread"])[0] == "Medium"
    assert grade(20)[0] == "Medium"
    assert grade(14)[0] == "Low"


def test_unsupported_numbers_handles_units_and_formats():
    allowed = allowed_numbers(["Median ₹8.5 L/yr; middle 50% ₹6.0 L–₹10.5 L (from 18 postings)",
                               "82 of 120 postings (68%)", "Adzuna lists 3,214 ads"])
    assert unsupported_numbers("Median pay is ₹8.5 L, middle 50% ₹6.0 L–₹10.5 L.", allowed) == []
    assert unsupported_numbers("That is ₹8,50,000 a year across 3,214 ads.", allowed) == []
    assert unsupported_numbers("SQL appears in 68% of ads (82 of 120).", allowed) == []
    assert unsupported_numbers("Python appears in 71% of ads.", allowed) == ["71%"]
    assert unsupported_numbers("Pay rose 12% this year.", allowed) == ["12%"]
