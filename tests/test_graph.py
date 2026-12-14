"""End-to-end graph tests: real LangGraph runtime, fake model + fake Adzuna transport."""

from __future__ import annotations

import math

from fakes import FakeAdzuna, FakeBrain, parse_fact_lines

from talent_scout.analytics.facts import allowed_numbers, unsupported_numbers
from talent_scout.schemas import BriefDraft, InsightDraft


def assert_traceable(brief):
    """Every number in every insight appears in the facts that insight cites."""
    facts = {f.id: f for f in brief.facts}
    for insight in brief.insights:
        allowed = allowed_numbers([facts[i].display for i in insight.fact_ids])
        assert unsupported_numbers(insight.statement, allowed) == [], insight.statement


def test_clear_request_goes_straight_through(make_runner):
    runner, brain, adzuna = make_runner()
    result = runner.start("Data Analyst, Bangalore")
    assert result.status == "done", "a clear request must not pause"
    brief = result.brief
    assert brief.status == "complete"
    assert brief.run_notes.questions_asked == []
    assert brief.request.role == "Data Analyst" and "Bangalore" in brief.request.location
    assert brief.run_notes.postings_analysed >= 40
    assert brief.hiring_outlook.rating == "Competitive"
    assert brief.recommendations.salary_band is not None
    assert {i.dimension for i in brief.insights} == {"demand", "compensation", "skills"}
    assert_traceable(brief)
    # the irrelevant 'Data Entry Operator' ads were rejected; reposts were collapsed
    assert all("Entry" not in s.title for s in brief.sources)
    assert brief.run_notes.dedupe.near_duplicates > 0
    # salary: Adzuna estimates excluded, monthly figures annualised
    salary = brief.market_data.salary
    assert salary.predicted_excluded > 0 and salary.annualised_from.get("month", 0) > 0
    assert len(brief.sources) == brief.run_notes.postings_analysed
    assert "## Run notes" in result.markdown and "Hiring outlook" in result.markdown


def test_ambiguous_request_pauses_and_resumes_on_same_thread(make_runner):
    runner, brain, _ = make_runner()
    first = runner.start("Engineer, Texas")
    assert first.status == "paused" and first.pause.kind == "clarify"
    questions = first.pause.payload["questions"]
    assert 1 <= len(questions) <= 3
    assert {q["field"] for q in questions} == {"role", "location"}

    done = runner.resume(first.thread_id, ["Software engineer", "Austin"])
    assert done.status == "done" and done.thread_id == first.thread_id
    brief = done.brief
    assert brief.request.role == "Software Engineer" and brief.request.location.startswith("Austin")
    assert [qa.answer for qa in brief.run_notes.questions_asked] == ["Software engineer", "Austin"]
    assert brain.calls.count("RequestInterpretation") == 2  # re-interpreted with the answers


def test_vague_answers_stop_after_max_rounds(make_runner):
    runner, brain, _ = make_runner()
    r1 = runner.start("Engineer, Texas")
    r2 = runner.resume(r1.thread_id, ["not sure", "whatever"])
    assert r2.status == "paused" and r2.pause.payload["round"] == 2     # asks again, differently
    r3 = runner.resume(r2.thread_id, "you decide")
    assert r3.status == "done"                                           # stops asking after 2 rounds
    notes = r3.brief.run_notes
    assert len({qa.round for qa in notes.questions_asked}) == 2
    assert any("Stopped asking" in a for a in notes.assumptions)
    assert r3.brief.request.role == "Software Engineer"


def test_niche_role_broadens_twice_then_continues_and_says_so(make_runner):
    adzuna = FakeAdzuna(inventory=lambda q, w, full_text: 6 if not full_text else 9)
    runner, _, _ = make_runner(adzuna=adzuna)
    brief = runner.start("Underwater Welder, Pune").brief
    notes = brief.run_notes
    assert len(notes.broadening) == 2, "broaden at most twice"
    assert not notes.coverage[-1].enough
    assert brief.status == "complete"
    assert any("directional" in w for w in notes.warnings)
    assert all(f.confidence == "Low" for f in brief.facts if f.sample_size < 15)
    assert notes.plan.location == "Maharashtra"  # second retry widened the city to its state
    assert notes.plan.max_days_old == 90


def test_more_than_200_postings_are_batched_in_parallel(make_runner):
    adzuna = FakeAdzuna(inventory=lambda q, w, f: 400)
    brain = FakeBrain(overrides={"tool_turn": lambda msgs, b: many_pages(msgs, b)})
    runner, brain, _ = make_runner(brain=brain, adzuna=adzuna, batch_size=25)
    brief = runner.start("Data Analyst, Bangalore").brief
    candidates = brief.run_notes.dedupe.candidates
    assert candidates > 200
    assert brain.calls.count("BatchTags") == math.ceil(candidates / 25)
    assert brief.run_notes.postings_analysed > 180
    assert_traceable(brief)


def many_pages(messages, brain):
    from langchain_core.messages import AIMessage
    if any(isinstance(m, AIMessage) and m.tool_calls for m in messages):
        return AIMessage("done")
    return AIMessage("", tool_calls=[brain._call({"title": "data analyst", "page": p}) for p in range(1, 7)])


def test_search_model_cannot_change_the_geography(make_runner):
    from langchain_core.messages import AIMessage

    def wander(messages, brain):
        if any(isinstance(m, AIMessage) and m.tool_calls for m in messages):
            return AIMessage("done")
        return AIMessage("", tool_calls=[brain._call({"title": "data analyst", "location": "Mumbai"}),
                                         brain._call({"title": "data analyst", "location": "Bengaluru"})])

    runner, _, adzuna = make_runner(brain=FakeBrain(overrides={"tool_turn": wander}))
    brief = runner.start("Data Analyst, Bangalore").brief
    first_round = [s for s in brief.run_notes.searches if s.fetch_round == 0]
    assert [s.location for s in first_round] == ["Bangalore", "Bengaluru"]
    assert "Bangalore / Bengaluru" in brief.run_notes.plan.describe()
    assert all("Mumbai" not in str(r.url) for r in adzuna.requests)


def test_a_search_model_that_never_searches_is_covered_by_planned_searches(make_runner):
    from langchain_core.messages import AIMessage

    brain = FakeBrain(overrides={"tool_turn": lambda messages, b: AIMessage("I would start with the obvious title.")})
    runner, brain, _ = make_runner(brain=brain)
    brief = runner.start("Data Analyst, Bangalore").brief
    assert brief.status == "complete"
    assert brain.tool_turns == 1, "code-run searches are not replayed to the model"
    assert {s.title for s in brief.run_notes.searches} == {"Data Analyst", "Business Intelligence Analyst"}
    assert any("made no searches" in w for w in brief.run_notes.warnings)


def test_rate_limits_are_retried_transparently(make_runner):
    adzuna = FakeAdzuna(fail=lambda n: 429 if n <= 2 else None)
    runner, _, _ = make_runner(adzuna=adzuna)
    brief = runner.start("Data Analyst, Bangalore").brief
    assert brief.status == "complete"
    assert not any(s.error for s in brief.run_notes.searches)


def test_jobs_api_down_produces_an_honest_empty_brief(make_runner):
    runner, _, _ = make_runner(adzuna=FakeAdzuna(fail=lambda n: 503))
    result = runner.start("Data Analyst, Bangalore")
    assert result.status == "done"
    assert result.brief.status == "insufficient_data"
    assert "searches failed" in result.brief.summary
    assert "No brief could be produced" in result.markdown


def test_bad_credentials_do_not_trigger_broadening(make_runner):
    runner, _, adzuna = make_runner(adzuna=FakeAdzuna(fail=lambda n: 410))
    brief = runner.start("Data Analyst, Bangalore").brief
    assert brief.status == "insufficient_data" and "credentials" in brief.summary
    assert brief.run_notes.broadening == []


def test_untraceable_numbers_are_rejected_and_retried(make_runner):
    attempts = []

    def flaky_brief(messages, brain):
        good = FakeBrain.default_BriefDraft(messages, brain)
        attempts.append(1)
        if len(attempts) == 1:  # first answer invents a number
            bad = InsightDraft(dimension="demand", statement="Demand grew 37% this quarter.", fact_ids=["D1"])
            return good.model_copy(update={"insights": [bad, *good.insights]})
        return good

    runner, brain, _ = make_runner(brain=FakeBrain(overrides={"BriefDraft": flaky_brief}))
    brief = runner.start("Data Analyst, Bangalore").brief
    assert len(attempts) == 2 and brief.status == "complete"
    assert not any("37%" in i.statement for i in brief.insights)


def test_persistently_invalid_brief_is_salvaged_not_crashed(make_runner):
    def always_bad(messages, brain):
        good = FakeBrain.default_BriefDraft(messages, brain)
        bad = InsightDraft(dimension="demand", statement="Demand grew 37% this quarter.", fact_ids=["D1"])
        return good.model_copy(update={"insights": [bad, *good.insights], "lead_skills": ["Telepathy"],
                                       "recommended_title": "Chief Vibes Officer"})

    runner, _, _ = make_runner(brain=FakeBrain(overrides={"BriefDraft": always_bad}))
    brief = runner.start("Data Analyst, Bangalore").brief
    assert brief.status == "complete"
    assert any("repaired" in w for w in brief.run_notes.warnings)
    assert not any("37%" in i.statement for i in brief.insights)
    assert all(s.skill != "Telepathy" for s in brief.recommendations.lead_skills)
    assert brief.recommendations.job_title == brief.market_data.top_titles[0].title  # ungrounded title replaced
    assert_traceable(brief)


def test_model_failure_falls_back_to_template_brief(make_runner):
    def broken(messages, brain):
        raise RuntimeError("model overloaded")

    runner, _, _ = make_runner(brain=FakeBrain(overrides={"BriefDraft": broken, "BatchTags": broken}))
    brief = runner.start("Data Analyst, Bangalore").brief
    assert brief.status == "fallback"
    assert brief.market_data.lexicon_fallback_share == 1.0
    assert brief.insights and brief.hiring_outlook is not None
    assert_traceable(brief)


def test_plan_review_edit_then_fetch(make_runner):
    runner, _, adzuna = make_runner()
    paused = runner.start("Data Analyst, Bangalore", review_plan=True)
    assert paused.status == "paused" and paused.pause.kind == "review_plan"
    assert adzuna.calls == 0, "nothing is fetched before the plan is approved"
    done = runner.resume(paused.thread_id, {"action": "edit", "plan": {"title_variants": "Data Analyst, BI Analyst",
                                                                        "max_days_old": 14}}, review_plan=True)
    assert done.status == "done"
    plan = done.brief.run_notes.plan
    assert plan.title_variants == ["Data Analyst", "BI Analyst"] and plan.max_days_old == 14
    assert "Edited by the user" in done.brief.run_notes.plan_review[0]


def test_plan_review_feedback_replans(make_runner):
    runner, brain, _ = make_runner()
    paused = runner.start("Data Analyst, Bangalore", review_plan=True)
    # resume() is not told about the plan review: the options the run started with are reused
    again = runner.resume(paused.thread_id, "Focus on fintech companies")
    assert again.status == "paused" and again.pause.kind == "review_plan"
    assert brain.calls.count("PlanDraft") == 2
    done = runner.resume(again.thread_id, "approve")
    assert done.status == "done"
    assert len(done.brief.run_notes.plan_review) == 2


def test_currency_preference_is_remembered_across_runs(make_runner):
    runner, _, _ = make_runner()
    first = runner.start("Data Analyst, Bangalore", form_details={"currency": "USD"}, user_id="csm-1").brief
    assert first.request.currency == "USD" and first.market_data.salary.fx is not None
    second = runner.start("Data Analyst, Bangalore", user_id="csm-1").brief
    assert second.request.currency == "USD"
    assert any("saved currency preference" in a for a in second.run_notes.assumptions)
    other_user = runner.start("Data Analyst, Bangalore", user_id="csm-2").brief
    assert other_user.request.currency == "INR"


def test_paused_run_resumes_from_a_new_process(make_runner, tmp_path):
    runner, _, _ = make_runner(persistent=True, data_dir=tmp_path)
    paused = runner.start("Engineer, Texas")
    assert paused.status == "paused"
    fresh, _, _ = make_runner(persistent=True, data_dir=tmp_path)  # new graph + new connections, same DB
    done = fresh.resume(paused.thread_id, ["Software engineer", "Austin"])
    assert done.status == "done" and done.brief.request.role == "Software Engineer"
    assert fresh.state(paused.thread_id)["run_options"] == {"user_id": "default", "review_plan": False}


def test_unsupported_country_asks_then_stops_gracefully(make_runner):
    runner, _, _ = make_runner()
    paused = runner.start("Data Analyst, Tokyo")
    assert paused.status == "paused"
    assert paused.pause.payload["questions"][0]["field"] == "country"
    r2 = runner.resume(paused.thread_id, "no idea")
    r3 = runner.resume(r2.thread_id, "skip") if r2.status == "paused" else r2
    assert r3.status == "done" and r3.brief.status == "insufficient_data"
    assert "outside Adzuna" in r3.brief.summary


def test_prompt_fact_sheet_is_parseable_and_numbered():
    from talent_scout.prompts import render_facts
    from talent_scout.schemas import Fact
    facts = [Fact(id="D1", dimension="demand", label="x", display="120 relevant postings analysed",
                  sample_size=120, support=120, confidence="High", confidence_reason="n=120")]
    assert parse_fact_lines(render_facts(facts))[0]["id"] == "D1"
    assert BriefDraft.model_fields["hiring_outlook"].annotation is not None
