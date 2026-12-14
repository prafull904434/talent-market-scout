"""Salary normalisation: one currency, one period (annual), robust percentiles.

Adzuna gives `salary_min`/`salary_max` in the local currency, usually already
annualised - but hourly, daily and monthly figures slip through, and many
values are Adzuna's own *predictions* rather than employer-stated pay.

Rules, in order:
1. Only employer-stated pay counts (`salary_is_predicted` postings are excluded).
2. One value per posting: the midpoint of min/max (or whichever is present).
3. Period: if the value is in the plausible *annual* range for its currency it is
   annual (Adzuna has normalised it - re-scaling from the ad text would double count).
   Below that range, a period stated in the ad ("$25/hr", "Rs 30,000 per month")
   or by the tagging LLM wins; otherwise the magnitude band decides.
4. Convert to the target currency, then drop values more than 4x away from the
   median (typos such as a missing zero) before computing percentiles.
"""

from __future__ import annotations

import re
import statistics
import threading
from dataclasses import dataclass

import httpx

from ..schemas import FxRate, Posting, PostingExtraction, SalaryStats

PERIOD_FACTORS = {"hour": 2080, "day": 260, "week": 52, "month": 12, "year": 1}

# Upper bounds (exclusive) of the hourly, daily and monthly bands per currency.
# Anything at or above the monthly bound is treated as annual. Day bands exist
# only where contractor day rates are common (UK / Eurozone / CH / PL).
PERIOD_BANDS: dict[str, tuple[float, float | None, float]] = {
    "USD": (250, None, 15_000),
    "CAD": (250, None, 15_000),
    "AUD": (300, None, 15_000),
    "NZD": (300, None, 15_000),
    "SGD": (300, None, 15_000),
    "GBP": (100, 1_500, 10_000),
    "EUR": (120, 1_500, 12_000),
    "CHF": (150, 2_000, 20_000),
    "PLN": (500, 3_000, 30_000),
    "INR": (2_000, None, 150_000),
    "BRL": (500, None, 30_000),
    "MXN": (2_000, None, 100_000),
    "ZAR": (2_000, None, 100_000),
}

_NUM = r"(?:[$£€₹]|rs\.?|inr|usd|gbp|eur|aud|cad|r)?\s?\d[\d,.]*\s?(?:lakhs?|lacs?|k|l)?"
_RANGE = rf"{_NUM}(?:\s?(?:-|–|to)\s?{_NUM})?"
_PERIOD_RE = re.compile(
    rf"{_RANGE}\s?(?:/|per|an|a)\s?(?P<period>hour|hr|day|week|wk|month|mo|annum|year|yr)\b"
    rf"|{_RANGE}\s?(?P<lpa>lpa|p\.a\.|pa\b|per annum)"
    rf"|(?P<rate>hourly|daily|day) rate",
    re.IGNORECASE,
)
_PERIOD_ALIASES = {
    "hour": "hour", "hr": "hour", "hourly": "hour",
    "day": "day", "daily": "day",
    "week": "week", "wk": "week",
    "month": "month", "mo": "month",
    "annum": "year", "year": "year", "yr": "year",
}


def stated_period(text: str) -> str | None:
    """Pay period stated next to a number in the ad text, or None if absent/contradictory."""
    found: set[str] = set()
    for match in _PERIOD_RE.finditer(text or ""):
        if match.group("lpa"):
            found.add("year")
        elif match.group("period"):
            found.add(_PERIOD_ALIASES[match.group("period").lower()])
        elif match.group("rate"):
            found.add(_PERIOD_ALIASES[match.group("rate").lower()])
    return found.pop() if len(found) == 1 else None


def detect_period(value: float, currency: str, text_period: str | None, llm_period: str | None) -> tuple[str, str]:
    """Return (period, method) for a raw salary value. method is 'magnitude' or 'stated'."""
    hourly_max, daily_max, monthly_max = PERIOD_BANDS.get(currency, PERIOD_BANDS["USD"])
    if value >= monthly_max:
        return "year", "magnitude"
    for candidate in (text_period, llm_period):
        if candidate and candidate in PERIOD_FACTORS and candidate != "year":
            return candidate, "stated"
    if value < hourly_max:
        return "hour", "magnitude"
    if daily_max and value < daily_max:
        return "day", "magnitude"
    return "month", "magnitude"


def pay_period(posting: Posting, tags: PostingExtraction | None, currency: str) -> str | None:
    """The period an employer-stated salary is quoted in (year/month/day/week/hour), or None without pay."""
    mid = posting_midpoint(posting)
    if not mid:
        return None
    period, _method = detect_period(mid, currency, stated_period(posting.description),
                                    tags.pay_period if tags else None)
    return period


def posting_midpoint(posting: Posting) -> float | None:
    low, high = posting.salary_min, posting.salary_max
    if low and high:
        low, high = min(low, high), max(low, high)
        return (low + high) / 2
    return low or high


# ---------------------------------------------------------------------------
# Currency conversion
# ---------------------------------------------------------------------------

# Fallback USD-based rates (ECB reference rates via frankfurter.dev, 2026-12-11).
STATIC_USD_RATES = {
    "USD": 1.0, "AUD": 1.5306, "BRL": 5.7373, "CAD": 1.4348, "CHF": 0.85924, "EUR": 0.92421,
    "GBP": 0.77177, "INR": 92.42, "MXN": 19.9094, "NZD": 1.8544, "PLN": 4.1289, "SGD": 1.2961,
    "ZAR": 17.473,
}
STATIC_RATES_DATE = "2026-12-11"


class FxProvider:
    """Live ECB rates from frankfurter.dev (free, no key) with a dated static fallback."""

    URL = "https://api.frankfurter.dev/v1/latest"

    def __init__(self, client: httpx.Client | None = None, live: bool = True):
        self._client = client
        self._live = live
        self._cache: dict[tuple[str, str], FxRate] = {}
        self._lock = threading.Lock()

    def rate(self, base: str, quote: str) -> FxRate:
        if base == quote:
            return FxRate(base=base, quote=quote, rate=1.0, as_of="-", source="same currency")
        with self._lock:
            if (base, quote) in self._cache:
                return self._cache[(base, quote)]
        fx = self._live_rate(base, quote) if self._live else None
        if fx is None:
            fx = FxRate(
                base=base,
                quote=quote,
                rate=STATIC_USD_RATES[quote] / STATIC_USD_RATES[base],
                as_of=STATIC_RATES_DATE,
                source="static ECB snapshot (live rate unavailable)",
            )
        with self._lock:
            self._cache[(base, quote)] = fx
        return fx

    def _live_rate(self, base: str, quote: str) -> FxRate | None:
        try:
            client = self._client or httpx.Client(timeout=5.0)
            response = client.get(self.URL, params={"from": base, "to": quote}, timeout=5.0)
            response.raise_for_status()
            payload = response.json()
            return FxRate(
                base=base,
                quote=quote,
                rate=float(payload["rates"][quote]),
                as_of=str(payload.get("date", "")),
                source="ECB reference rate via frankfurter.dev",
            )
        except Exception:  # network/parse failure -> static fallback
            return None


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


@dataclass
class _Normalised:
    posting_id: str
    annual: float
    period: str


def _quantile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated quantile (same as numpy's default / statistics 'inclusive')."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lower = int(pos)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (pos - lower)


def salary_stats(
    postings: list[Posting],
    extractions: dict[str, PostingExtraction],
    local_currency: str,
    target_currency: str,
    fx: FxProvider,
) -> SalaryStats:
    """Annual salary distribution of employer-stated pay, in `target_currency`."""
    predicted = sum(1 for p in postings if p.salary_is_predicted and (p.salary_min or p.salary_max))
    rate = fx.rate(local_currency, target_currency)
    normalised: list[_Normalised] = []
    for posting in postings:
        if not posting.discloses_pay:
            continue
        period = pay_period(posting, extractions.get(posting.id), local_currency)
        if period is None:
            continue
        normalised.append(_Normalised(posting.id, posting_midpoint(posting) * PERIOD_FACTORS[period] * rate.rate, period))

    outliers = 0
    if len(normalised) >= 5:
        median = statistics.median(n.annual for n in normalised)
        kept = [n for n in normalised if median / 4 <= n.annual <= median * 4]
        outliers = len(normalised) - len(kept)
        normalised = kept

    values = sorted(n.annual for n in normalised)
    annualised_from: dict[str, int] = {}
    for n in normalised:
        if n.period != "year":
            annualised_from[n.period] = annualised_from.get(n.period, 0) + 1

    stats = SalaryStats(
        currency=target_currency,
        analysed=len(postings),
        disclosed=len(values),
        predicted_excluded=predicted,
        outliers_excluded=outliers,
        annualised_from=annualised_from,
        fx=rate if local_currency != target_currency else None,
        posting_ids=[n.posting_id for n in normalised],
    )
    if values:
        stats.p25 = _quantile(values, 0.25)
        stats.median = _quantile(values, 0.5)
        stats.p75 = _quantile(values, 0.75)
        stats.p90 = _quantile(values, 0.9)
        stats.minimum, stats.maximum = values[0], values[-1]
    return stats


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

CURRENCY_SYMBOLS = {
    "USD": "$", "GBP": "£", "EUR": "€", "INR": "₹", "AUD": "A$", "CAD": "C$", "NZD": "NZ$",
    "SGD": "S$", "CHF": "CHF ", "BRL": "R$", "MXN": "MX$", "PLN": "PLN ", "ZAR": "R ",
}


def format_money(value: float | None, currency: str) -> str:
    """Compact, CSM-friendly money: ₹8.5 L, ₹1.20 Cr, $95k, £42.5k."""
    if value is None:
        return "n/a"
    symbol = CURRENCY_SYMBOLS.get(currency, f"{currency} ")
    if currency == "INR":
        if value >= 1e7:
            return f"₹{value / 1e7:.2f} Cr"
        if value >= 1e5:
            return f"₹{value / 1e5:.1f} L"
        return f"₹{value:,.0f}"
    if value >= 1e6:
        return f"{symbol}{value / 1e6:.2f}M"
    if value >= 1e4:
        return f"{symbol}{value / 1e3:.0f}k"
    if value >= 1e3:
        return f"{symbol}{value / 1e3:.1f}k"
    return f"{symbol}{value:,.0f}"


def format_pay(posting: Posting, currency: str, tags: PostingExtraction | None = None) -> str | None:
    """Raw pay as advertised, for the sources table, with the period it was quoted in."""
    if not (posting.salary_min or posting.salary_max):
        return None
    low, high = posting.salary_min, posting.salary_max
    text = (
        f"{format_money(low, currency)}–{format_money(high, currency)}"
        if low and high and low != high
        else format_money(low or high, currency)
    )
    if posting.salary_is_predicted:  # Adzuna's estimates are annual
        return f"{text} a year (Adzuna estimate)"
    return f"{text} {_PER.get(pay_period(posting, tags, currency) or 'year', 'a year')}"


_PER = {"hour": "an hour", "day": "a day", "week": "a week", "month": "a month", "year": "a year"}
