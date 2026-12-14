"""structured_call: validation-feedback retries, fallback model, fail-fast configuration errors."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from talent_scout.config import Settings
from talent_scout.llm import LLMConfigurationError, StructuredOutputError, _supports_effort, structured_call
from talent_scout.schemas import PlanDraft

GOOD = PlanDraft(title_variants=["Data Analyst"], relevance_keywords=["analyst"], distance_km=30,
                 max_days_old=30, target_postings=150, rationale="ok")
BAD = GOOD.model_copy(update={"title_variants": ["Data Scientist"]})


def no_scientists(draft: PlanDraft) -> list[str]:
    return ["neighbouring role used"] if "Data Scientist" in draft.title_variants else []


class StubModel:
    """Minimal stand-in for a chat model's with_structured_output(...).invoke()."""

    def __init__(self, name: str, behaviour):
        self.model, self.behaviour, self.seen = name, behaviour, []

    def with_structured_output(self, schema, method=None, include_raw=False):
        stub = self

        class Runnable:
            def invoke(self, messages):
                stub.seen.append(list(messages))
                return stub.behaviour(len(stub.seen))

        return Runnable()


class StubFactory:
    def __init__(self, primary, fallback=None):
        self.primary, self.backup, self.settings = primary, fallback, Settings()

    def for_purpose(self, purpose):
        return self.primary

    def fallback(self, purpose):
        return self.backup


def parsed(value):
    return lambda n: {"raw": None, "parsed": value, "parsing_error": None}


def test_rejected_answer_is_retried_with_the_problems_listed():
    primary = StubModel("primary", lambda n: {"parsed": BAD if n == 1 else GOOD, "parsing_error": None})
    result = structured_call(StubFactory(primary), "plan", PlanDraft, [HumanMessage("task")], validate=no_scientists)
    assert result == GOOD and len(primary.seen) == 2
    task, previous, feedback = primary.seen[1]
    # turns alternate user / assistant / user: the rejected answer is replayed as the model's own turn
    assert isinstance(task, HumanMessage) and isinstance(previous, AIMessage) and isinstance(feedback, HumanMessage)
    assert "Data Scientist" in previous.content
    assert "rejected by validation" in feedback.content and "neighbouring role used" in feedback.content


def test_unparseable_output_counts_as_a_problem():
    primary = StubModel("primary", lambda n: {"parsed": None, "parsing_error": "bad json"} if n < 3 else
                        {"parsed": GOOD, "parsing_error": None})
    assert structured_call(StubFactory(primary), "plan", PlanDraft, []) == GOOD


def test_provider_error_moves_to_the_fallback_model():
    def boom(n):
        raise RuntimeError("overloaded")

    primary, backup = StubModel("primary", boom), StubModel("backup", parsed(GOOD))
    assert structured_call(StubFactory(primary, backup), "plan", PlanDraft, []) == GOOD
    assert len(primary.seen) == 1, "an erroring model is not retried by us (the SDK already retried)"


def test_persistent_failure_raises_with_the_last_schema_valid_answer():
    primary, backup = StubModel("primary", parsed(BAD)), StubModel("backup", parsed(BAD))
    with pytest.raises(StructuredOutputError) as caught:
        structured_call(StubFactory(primary, backup), "plan", PlanDraft, [], validate=no_scientists)
    assert caught.value.last_parsed == BAD
    assert len(primary.seen) == len(backup.seen) == Settings().llm_attempts


class ChatAnthropic(StubModel):
    """A stub that identifies as a Claude model (the refusal-fallback beta is Claude-only)."""


def sdk_error(name: str, message: str, **attributes) -> Exception:
    """An exception shaped like one from a provider SDK (class name plus status attributes)."""
    return type(name, (Exception,), attributes)(message)


def wrapped(inner: Exception) -> Exception:
    outer = RuntimeError("model call failed")  # integrations often re-raise SDK errors as their own type
    outer.__cause__ = inner
    return outer


def raising(error: Exception):
    def behaviour(n):
        raise error

    return behaviour


@pytest.mark.parametrize("model_type, error", [
    (StubModel, sdk_error("AuthenticationError", "invalid x-api-key")),  # Anthropic / OpenAI-style SDKs
    (StubModel, sdk_error("NotFoundError", "model: claude-nope")),
    (StubModel, sdk_error("ChatGoogleGenerativeAIError", "400 API key not valid. Please pass a valid API key.")),
    (StubModel, sdk_error("HTTPStatusError", "Error response 401", response=SimpleNamespace(status_code=401))),
    (StubModel, sdk_error("ResponseError", "model 'qwen3' not found", status_code=404)),  # Ollama
    (StubModel, wrapped(sdk_error("ClientError", "denied", code=403))),
    (ChatAnthropic, sdk_error("BadRequestError", "fallbacks is not enabled for this beta")),
])
def test_configuration_errors_fail_fast(model_type, error):
    with pytest.raises(LLMConfigurationError) as caught:
        structured_call(StubFactory(model_type("primary", raising(error)), StubModel("backup", parsed(GOOD))),
                        "plan", PlanDraft, [])
    if model_type is ChatAnthropic:
        assert "SCOUT_SERVER_FALLBACKS=off" in str(caught.value)


@pytest.mark.parametrize("error", [
    sdk_error("RateLimitError", "slow down", status_code=429),
    sdk_error("InternalServerError", "boom", status_code=500),
    sdk_error("BadRequestError", "prompt is too long", status_code=400),
    sdk_error("BadRequestError", "unknown beta header", status_code=400),  # only fatal for Claude models
    RuntimeError("overloaded"),
])
def test_transient_or_request_errors_move_on_to_the_fallback(error):
    backup = StubModel("backup", parsed(GOOD))
    assert structured_call(StubFactory(StubModel("primary", raising(error)), backup), "plan", PlanDraft, []) == GOOD


def test_effort_is_only_sent_to_models_that_accept_it():
    assert _supports_effort("claude-opus-5-5") and _supports_effort("claude-haiku-5-5")
    assert _supports_effort("claude-sonnet-4-6") and _supports_effort("claude-opus-4-5")
    assert not _supports_effort("claude-sonnet-4-5") and not _supports_effort("gpt-5-mini")
