"""Provider-neutral models: which key selects which model, per-provider options, and two real wire formats."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from local_server import RecordingServer

from talent_scout import config
from talent_scout.config import PROVIDER_BY_ID, PROVIDERS, Settings, resolve_model
from talent_scout.llm import LLMConfigurationError, LLMFactory, _structured_method, structured_call
from talent_scout.schemas import PlanDraft

PLAN = {"title_variants": ["Data Analyst"], "relevance_keywords": ["analyst"], "exclude_keywords": [],
        "location_aliases": [], "distance_km": 30, "max_days_old": 30, "target_postings": 150, "rationale": "ok"}


@pytest.fixture
def env(monkeypatch):
    """No provider keys or model settings, whatever the developer's own .env holds; Adzuna keys present."""
    for name in ("SCOUT_MODEL", "SCOUT_EXTRACTION_MODEL", "SCOUT_FALLBACK_MODEL",
                 *(var for p in PROVIDERS for var in p.key_vars)):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ADZUNA_APP_ID", "id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "key")
    return monkeypatch


# --------------------------------------------------------------------------- choosing the model


@pytest.mark.parametrize("provider", [p for p in PROVIDERS if p.key_vars and p.model], ids=lambda p: p.id)
def test_a_single_key_selects_its_provider(env, provider):
    env.setenv(provider.key_vars[0], "secret")
    settings = Settings.from_env()
    assert settings.model == f"{provider.id}:{provider.model}"
    problems = settings.problems()
    if config._installed(provider.module):
        assert problems == []
    else:  # optional integration not installed in this environment: the fix is spelled out
        assert len(problems) == 1 and f"pip install {provider.package}" in problems[0]


@pytest.mark.parametrize("var", ["GEMINI_API_KEY", "GOOGLE_API_KEY"])
def test_a_gemini_key_works_under_either_name(env, var):
    env.setenv(var, "secret")
    assert Settings.from_env().model == "google_genai:gemini-flash-latest"


def test_with_several_keys_the_first_listed_provider_wins_unless_scout_model_picks(env):
    env.setenv("GEMINI_API_KEY", "g")
    env.setenv("ANTHROPIC_API_KEY", "a")
    settings = Settings.from_env()
    assert settings.model == "anthropic:claude-opus-5-5" and settings.fallback_model == "anthropic:claude-sonnet-5-5"
    env.setenv("SCOUT_MODEL", "gemini")
    settings = Settings.from_env()
    assert settings.model == "google_genai:gemini-flash-latest" and settings.fallback_model is None


@pytest.mark.parametrize("spec, expected", [
    ("gemini", "google_genai:gemini-flash-latest"),
    ("Gemini:gemini-3.6-flash", "google_genai:gemini-3.6-flash"),
    ("claude:claude-haiku-5-5", "anthropic:claude-haiku-5-5"),
    ("claude-sonnet-5-5", "anthropic:claude-sonnet-5-5"),
    ("gpt-6-luna", "openai:gpt-6-luna"),
    ("mistral", "mistralai:mistral-medium-latest"),
    ("ollama:llama3.1:8b", "ollama:llama3.1:8b"),
    ("together:meta-llama/Llama-3.3-70B-Instruct-Turbo", "together:meta-llama/Llama-3.3-70B-Instruct-Turbo"),
    ("mystery-model", "mystery-model"),
])
def test_model_settings_are_normalised(spec, expected):
    assert resolve_model(spec) == expected


def test_the_model_in_use_is_named_for_people(env):
    env.setenv("GEMINI_API_KEY", "g")
    assert Settings.from_env().model_summary() == "Google Gemini · gemini-flash-latest"
    env.setenv("ANTHROPIC_API_KEY", "a")
    assert Settings.from_env().model_summary() == (
        "Anthropic (Claude) · claude-opus-5-5 (fallback anthropic:claude-sonnet-5-5)")


def test_extraction_and_fallback_settings_are_normalised_too(env):
    env.setenv("ANTHROPIC_API_KEY", "a")
    env.setenv("SCOUT_EXTRACTION_MODEL", "claude-haiku-5-5")
    env.setenv("SCOUT_FALLBACK_MODEL", "none")
    settings = Settings.from_env()
    assert settings.extraction_model == "anthropic:claude-haiku-5-5" and settings.fallback_model is None


# --------------------------------------------------------------------------- explaining what is missing


def test_without_any_key_every_option_is_listed(env):
    (problem,) = Settings.from_env().problems()
    for option in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "SCOUT_MODEL=ollama"):
        assert option in problem


def test_a_chosen_provider_without_its_key_is_reported(env):
    env.setattr(config, "_installed", lambda module: True)
    env.setenv("SCOUT_MODEL", "groq:openai/gpt-oss-120b")
    assert Settings.from_env().problems() == ["SCOUT_MODEL uses Groq but GROQ_API_KEY is not set in .env."]


def test_a_missing_integration_package_comes_with_the_install_command(env):
    env.setattr(config, "_installed", lambda module: module != "langchain_mistralai")
    env.setenv("MISTRAL_API_KEY", "m")
    (problem,) = Settings.from_env().problems()
    assert "pip install langchain-mistralai" in problem and ".[mistral]" in problem


def test_a_provider_hosting_many_models_asks_which_one(env):
    env.setattr(config, "_installed", lambda module: True)
    env.setenv("OPENROUTER_API_KEY", "o")
    (problem,) = Settings.from_env().problems()
    assert "SCOUT_MODEL=openrouter:<model>" in problem


def test_a_local_ollama_model_needs_no_key(env):
    env.setattr(config, "_installed", lambda module: True)
    env.setenv("SCOUT_MODEL", "ollama:qwen3")
    assert Settings.from_env().problems() == []


def test_a_model_setting_without_a_provider_is_reported(env):
    env.setenv("SCOUT_MODEL", "mystery-model")
    (problem,) = Settings.from_env().problems()
    assert "does not name a model provider" in problem


# --------------------------------------------------------------------------- building models


@pytest.mark.parametrize("spec, purpose, expected, method", [
    ("anthropic:claude-opus-5-5", "brief", {"max_tokens": 16000, "max_retries": 3}, "json_schema"),
    ("openai:gpt-6.1-terra", "extract", {"use_responses_api": True, "reasoning_effort": "low"}, "function_calling"),
    ("openai:gpt-4.1", "extract", {"use_responses_api": None, "reasoning_effort": None}, "function_calling"),
    ("google_genai:gemini-flash-latest", "plan", {"max_retries": 3, "timeout": 180.0}, "json_schema"),
    ("groq:openai/gpt-oss-120b", "plan", {"max_retries": 3}, "function_calling"),
    ("deepseek:deepseek-flash", "brief", {"max_tokens": 16000}, "function_calling"),
    ("ollama:llama3.1:8b", "plan", {"model": "llama3.1:8b", "num_ctx": 16384}, "json_schema"),
], ids=lambda value: value if isinstance(value, str) and ":" in value else "")
def test_models_are_built_with_provider_specific_options(env, spec, purpose, expected, method):
    provider = PROVIDER_BY_ID[spec.partition(":")[0]]
    pytest.importorskip(provider.module)
    for var in provider.key_vars:
        env.setenv(var, "secret")
    model = LLMFactory(Settings(model=spec))._build(spec, purpose)
    for name, value in expected.items():
        assert getattr(model, name) == value, name
    assert _structured_method(model) == method


def test_a_model_that_cannot_be_created_is_a_configuration_error(env):
    with pytest.raises(LLMConfigurationError, match="nosuch:model"):
        LLMFactory(Settings(model="nosuch:model")).for_purpose("plan")


# --------------------------------------------------------------------------- wire formats (local server, no network)


class LocalFactory(LLMFactory):
    """The real factory and integrations, pointed at a local recording server."""

    def __init__(self, settings: Settings, url: str):
        super().__init__(settings)
        self.url = url

    def _options(self, provider, name, purpose):
        return {**super()._options(provider, name, purpose), "base_url": self.url, "max_retries": 0}


@pytest.fixture
def server():
    recording = RecordingServer()
    yield recording
    recording.close()


def no_scientists(draft: PlanDraft) -> list[str]:
    return ["neighbouring role used"] if "Data Scientist" in draft.title_variants else []


def test_openai_reasoning_models_answer_through_the_responses_api(env, server):
    pytest.importorskip("langchain_openai")
    env.setenv("OPENAI_API_KEY", "secret")
    server.replies.append({
        "id": "resp_1", "object": "response", "created_at": 1765000000, "status": "completed",
        "model": "gpt-6.1-terra", "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "output": [{"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "PlanDraft",
                    "arguments": json.dumps(PLAN), "status": "completed"}],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    })
    factory = LocalFactory(Settings(model="openai:gpt-6.1-terra", fallback_model=None), server.url + "/v1")
    plan = structured_call(factory, "plan", PlanDraft, [SystemMessage("rules"), HumanMessage("task")])
    (path, body), = server.requests
    assert plan == PlanDraft(**PLAN)
    assert path == "/v1/responses" and body["reasoning"] == {"effort": "low"}
    assert body["tool_choice"] == {"type": "function", "name": "PlanDraft"}


def gemini_reply(payload: dict) -> dict:
    return {"candidates": [{"content": {"role": "model", "parts": [{"text": json.dumps(payload)}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15}}


def test_gemini_gets_a_json_schema_and_alternating_turns_on_a_retry(env, server):
    pytest.importorskip("langchain_google_genai")
    env.setenv("GEMINI_API_KEY", "secret")
    server.replies += [gemini_reply({**PLAN, "title_variants": ["Data Scientist"]}), gemini_reply(PLAN)]
    factory = LocalFactory(Settings(model="google_genai:gemini-flash-latest", fallback_model=None), server.url)
    plan = structured_call(factory, "plan", PlanDraft, [SystemMessage("rules"), HumanMessage("task")],
                           validate=no_scientists)
    assert plan == PlanDraft(**PLAN)
    (_, first), (_, retry) = server.requests
    assert "responseJsonSchema" in first["generationConfig"]
    assert [turn["role"] for turn in retry["contents"]] == ["user", "model", "user"]
