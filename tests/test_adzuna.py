"""Adzuna client: retries, fail-fast auth errors, caching, defensive parsing."""

from __future__ import annotations

import httpx
import pytest

from talent_scout.adzuna import AdzunaAuthError, AdzunaBadRequestError, AdzunaClient, AdzunaUnavailableError
from talent_scout.schemas import Posting


def client_for(handler, **kw) -> tuple[AdzunaClient, list[float]]:
    sleeps: list[float] = []
    client = AdzunaClient("id", "key", http=httpx.Client(transport=httpx.MockTransport(handler)),
                          sleep=sleeps.append, requests_per_minute=1000, **{"cache_ttl_hours": 0, **kw})
    return client, sleeps


def ok(count=1, results=None):
    return httpx.Response(200, json={"count": count, "results": results or [{"id": "1", "title": "Data Analyst"}]})


def test_retries_rate_limit_honouring_retry_after():
    responses = iter([httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(503), ok()])
    client, sleeps = client_for(lambda r: next(responses))
    result = client.search("in", title_only="data analyst", where="Bangalore")
    assert result.count == 1 and result.attempts == 3
    assert sleeps[0] == 7.0 and len(sleeps) == 2


def test_timeouts_exhaust_attempts():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)
    client, sleeps = client_for(handler, max_attempts=3)
    with pytest.raises(AdzunaUnavailableError, match="timed out"):
        client.search("in", title_only="x")
    assert len(sleeps) == 2


@pytest.mark.parametrize("status", [401, 403, 410])
def test_auth_errors_fail_fast(status):
    calls = []
    client, _ = client_for(lambda r: calls.append(r) or httpx.Response(status))
    with pytest.raises(AdzunaAuthError):
        client.search("in", title_only="x")
    assert len(calls) == 1


def test_bad_request_is_not_retried():
    calls = []
    client, _ = client_for(lambda r: calls.append(r) or httpx.Response(400, text="unknown location"))
    with pytest.raises(AdzunaBadRequestError, match="unknown location"):
        client.search("in", title_only="x", where="Atlantis")
    assert len(calls) == 1


def test_query_parameters_and_cache(tmp_path):
    seen = []
    client, _ = client_for(lambda r: seen.append(r) or ok(5), cache_dir=tmp_path, cache_ttl_hours=1)
    first = client.search("IN", page=2, title_only="data analyst", where="Bangalore", distance=30, max_days_old=30)
    second = client.search("IN", page=2, title_only="data analyst", where="Bangalore", distance=30, max_days_old=30)
    assert not first.cached and second.cached and len(seen) == 1
    params = seen[0].url.params
    assert seen[0].url.path.endswith("/jobs/in/search/2")
    assert params["title_only"] == "data analyst" and params["results_per_page"] == "50"
    assert params["sort_by"] == "date" and "what" not in params


def test_posting_parsing_is_defensive():
    raw = {"id": 42, "title": "<strong>Data</strong> Analyst &amp; BI", "salary_min": "500000",
           "salary_max": None, "salary_is_predicted": "1", "created": "2026-12-01T10:00:00Z",
           "company": {"display_name": "Acme"}, "location": {"display_name": "Bangalore", "area": ["India"]}}
    p = Posting.from_adzuna(raw, query="data analyst", fetch_round=0)
    assert p.id == "42" and p.title == "Data Analyst & BI"
    assert p.salary_min == 500_000 and p.salary_max is None and p.salary_is_predicted
    assert not p.discloses_pay
    assert Posting.from_adzuna({"title": "no id"}, query="", fetch_round=0) is None
