"""The Streamlit UI, driven headlessly with streamlit.testing (fake model + fake Adzuna, no network)."""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from conftest import fake_deps
from fakes import FakeBrain
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
KEYS = {"ADZUNA_APP_ID": "test-id", "ADZUNA_APP_KEY": "test-key", "ANTHROPIC_API_KEY": "test-key"}


@pytest.fixture
def brain():
    return FakeBrain()


@pytest.fixture
def new_session(monkeypatch, tmp_path, brain):
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("talent_scout.deps.build_deps", lambda settings=None: fake_deps(tmp_path, brain))
    st.cache_resource.clear()  # one runner per test (the app caches it per server process)
    yield lambda: AppTest.from_file(APP, default_timeout=120)
    st.cache_resource.clear()


def click(at: AppTest, label: str) -> AppTest:
    next(b for b in at.button if b.label == label).click()
    return at.run()


def test_ambiguous_request_pauses_in_the_ui_then_shows_the_brief(new_session):
    at = new_session().run()
    assert not at.exception
    at.text_input(key="request_text").set_value("Engineer, Texas")
    at = click(at, "Build the brief")
    assert not at.exception
    assert at.title[0].value == "A quick check before searching"
    assert [r.label for r in at.radio] == ["Which engineering discipline?", "All of Texas or one city?"]

    at.text_input[0].set_value("Software engineer")  # typed answer wins over the radio
    at.radio[1].set_value("Austin")
    at = click(at, "Continue")
    assert not at.exception
    assert at.title[0].value.startswith("Software Engineer · Austin")
    assert at.metric[0].value == "Competitive"
    assert any(b.label == "Download JSON" for b in at.get("download_button"))


def test_plan_review_pause_in_the_ui(new_session):
    at = new_session().run()
    at.toggle[0].set_value(True)
    at.text_input(key="request_text").set_value("Data Analyst, Bangalore")
    at = click(at, "Build the brief")
    assert at.title[0].value == "Review the search plan"
    at = click(at, "Approve and search")
    assert not at.exception
    assert at.title[0].value.startswith("Data Analyst · Bangalore")


def test_paused_run_survives_a_page_reload(new_session):
    first = new_session().run()
    first.text_input(key="request_text").set_value("Engineer, Texas")
    first = click(first, "Build the brief")
    thread = first.query_params["thread"]
    thread = thread[0] if isinstance(thread, list) else thread

    reloaded = new_session()  # a new browser session: empty session state, same URL
    reloaded.query_params["thread"] = thread
    reloaded.run()
    assert reloaded.title[0].value == "A quick check before searching"


def test_missing_keys_are_explained_instead_of_crashing(new_session, monkeypatch):
    for name in KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = new_session().run()
    assert not at.exception
    assert "ADZUNA_APP_ID" in at.sidebar.error[0].value
    assert next(b for b in at.button if b.label == "Build the brief").disabled


def reject_api_key(messages, brain):
    raise type("AuthenticationError", (Exception,), {})("invalid x-api-key")  # what the Anthropic SDK raises


@pytest.mark.parametrize("brain", [FakeBrain(overrides={"RequestInterpretation": reject_api_key})])
def test_a_rejected_api_key_is_reported_not_crashed(new_session):
    at = new_session().run()
    at.text_input(key="request_text").set_value("Data Analyst, Bangalore")
    at = click(at, "Build the brief")
    assert not at.exception
    assert "invalid x-api-key" in at.error[0].value and "API key" in at.error[0].value
