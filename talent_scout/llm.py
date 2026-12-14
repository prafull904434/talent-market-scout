"""Model construction and reliable structured output.

`LLMFactory` builds one chat model per purpose (intake, planning, search
operator, tagging, brief writing) through LangChain's `init_chat_model`, so the
provider is a config choice (see `config.PROVIDERS`). Provider-specific tuning
is confined to `LLMFactory._options`. `structured_call` is the only way nodes
get structured data from a model:

  1. ask for a Pydantic schema (native JSON-schema output where the provider
     enforces it - Claude, Gemini, Ollama - and forced tool calling elsewhere);
  2. run a semantic validator (e.g. "every fact id you cite exists") and, if it
     fails, re-ask with the specific problems listed - up to N attempts;
  3. if the primary model keeps failing or errors, repeat with the fallback model;
  4. otherwise raise StructuredOutputError so the node can degrade gracefully.

Configuration problems (bad API key, unknown model) are re-raised immediately:
retrying cannot fix them and silently degrading would hide them.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Literal, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel

from .config import Settings

Purpose = Literal["intake", "plan", "gather", "extract", "brief"]
T = TypeVar("T", bound=BaseModel)

# Reasoning effort per call site, for models that take one (Claude `effort`, OpenAI
# `reasoning_effort`). Extraction-style steps run low; writing the brief gets more room.
EFFORT: dict[str, str] = {"intake": "low", "plan": "low", "gather": "low", "extract": "low", "brief": "medium"}

# Models that accept the server-side refusal fallback (beta) - a refused request is
# transparently retried on another model instead of returning an empty answer.
_SERVER_FALLBACK_MODELS = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")
# Integrations known to accept `timeout` / `max_retries` (checked against each package).
_TRANSPORT_OPTIONS = {"anthropic", "openai", "google_genai", "mistralai", "groq", "deepseek", "xai", "openrouter"}
# Native JSON-schema output (the provider enforces the schema); every other model uses forced tool calling,
# which any tool-capable model supports.
_JSON_SCHEMA_MODELS = {"ChatAnthropic", "ChatGoogleGenerativeAI", "ChatOllama"}
# OpenAI reasoning models; their function calling needs the Responses API.
_OPENAI_REASONING = re.compile(r"(gpt-[5-9]|o[1-9])")

# Errors retrying cannot fix, recognised across provider SDKs by class name, HTTP status or message.
_FATAL_NAMES = re.compile(r"Authentication|PermissionDenied|Unauthenticated|Unauthori[sz]ed|NotFound")
_FATAL_STATUS = {401, 403, 404}
_FATAL_TEXT = re.compile(r"api[ _-]?key (?:is )?(?:not valid|invalid)|invalid[ _-]api[ _-]?key|incorrect api key", re.I)


class StructuredOutputError(RuntimeError):
    def __init__(self, label: str, problems: list[str], last_parsed: BaseModel | None = None):
        self.problems = problems
        self.last_parsed = last_parsed  # schema-valid but semantically rejected answer, if any
        super().__init__(f"{label}: no valid structured output ({'; '.join(problems[-3:])})")


class LLMConfigurationError(RuntimeError):
    """The model provider rejected the request in a way retries cannot fix."""


def raise_if_fatal(exc: Exception, model: BaseChatModel) -> None:
    """Re-raise provider errors that retrying or degrading cannot fix (bad key, unknown model)."""
    label, kind = _model_label(model), type(model).__name__
    for error in _causes(exc):
        status = _status_code(error)
        if _FATAL_NAMES.search(type(error).__name__) or status in _FATAL_STATUS or _FATAL_TEXT.search(str(error)):
            hint = " Check the model name." if status == 404 or "NotFound" in type(error).__name__ else ""
            raise LLMConfigurationError(f"{label}: {type(exc).__name__}: {exc}{hint}") from exc
        if kind == "ChatOllama" and (isinstance(error, ConnectionError) or type(error).__name__ == "ConnectError"):
            raise LLMConfigurationError(f"Could not reach Ollama for {label} ({exc}). Start it with `ollama serve` "
                                        f"and pull the model with `ollama pull {label}`.") from exc
    if kind == "ChatAnthropic" and type(exc).__name__ == "BadRequestError" and re.search(
            r"fallback|beta", str(exc), re.IGNORECASE):
        raise LLMConfigurationError(
            f"{label} rejected the refusal-fallback beta ({exc}). "
            "Set SCOUT_SERVER_FALLBACKS=off in .env to run without it."
        ) from exc


def _causes(exc: BaseException) -> Iterator[BaseException]:
    """The exception and what it wraps (integrations often re-raise SDK errors as their own type)."""
    seen: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and len(seen) < 6 and all(current is not s for s in seen):
        seen.append(current)
        yield current
        current = current.__cause__ or current.__context__


def _status_code(error: BaseException) -> int | None:
    for value in (getattr(error, "status_code", None), getattr(error, "code", None),
                  getattr(getattr(error, "response", None), "status_code", None)):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _supports_effort(model: str) -> bool:
    match = re.match(r"claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d+))?", model)
    if not match:
        return False
    family, major, minor = match.group(1), int(match.group(2)), int(match.group(3) or 0)
    if major >= 5:
        return True
    return major == 4 and (minor >= 6 or (family == "opus" and minor == 5))


class LLMFactory:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._cache: dict[str, BaseChatModel] = {}

    def model_name(self, purpose: Purpose) -> str:
        return self.settings.extraction_model if purpose == "extract" else self.settings.model

    def for_purpose(self, purpose: Purpose) -> BaseChatModel:
        return self._build(self.model_name(purpose), purpose)

    def fallback(self, purpose: Purpose) -> BaseChatModel | None:
        name = self.settings.fallback_model
        if not name or name == self.model_name(purpose):
            return None
        return self._build(name, purpose)

    def describe(self) -> dict[str, str]:
        models = {"primary": self.settings.model, "tagging": self.settings.extraction_model}
        if self.settings.fallback_model:
            models["fallback"] = self.settings.fallback_model
        return models

    def _build(self, spec: str, purpose: Purpose) -> BaseChatModel:
        key = f"{spec}|{purpose}"
        if key not in self._cache:
            provider, _, name = spec.partition(":")  # Ollama names keep their own colons ("llama3.1:8b")
            try:
                self._cache[key] = init_chat_model(name, model_provider=provider,
                                                   **self._options(provider, name, purpose))
            except (ImportError, ValueError) as exc:  # integration not installed, unknown provider, bad option
                raise LLMConfigurationError(f"Cannot create the model {spec!r}: {exc}") from exc
        return self._cache[key]

    def _options(self, provider: str, name: str, purpose: Purpose) -> dict[str, Any]:
        """Constructor options for one model: shared transport settings plus per-provider tuning."""
        settings = self.settings
        if provider == "ollama":
            return {"num_ctx": settings.ollama_num_ctx}  # local server: no API retries/timeouts to set
        options: dict[str, Any] = {}
        if provider in _TRANSPORT_OPTIONS:
            options.update(max_retries=3, timeout=settings.llm_timeout_s)
        if provider == "anthropic":
            options["max_tokens"] = settings.llm_max_tokens  # required by the Messages API
            if _supports_effort(name):
                options["effort"] = EFFORT[purpose]
            if settings.server_fallbacks and name.startswith(_SERVER_FALLBACK_MODELS):
                options["betas"] = ["server-side-fallback-2026-07-01"]
                options["model_kwargs"] = {"fallbacks": "default"}
        elif provider == "openai" and _OPENAI_REASONING.match(name):
            options.update(use_responses_api=True, reasoning_effort=EFFORT[purpose])
        elif provider == "deepseek":
            options["max_tokens"] = settings.llm_max_tokens  # its API default is too short for a full brief
        return options


def _structured_method(model: BaseChatModel) -> str:
    return "json_schema" if type(model).__name__ in _JSON_SCHEMA_MODELS else "function_calling"


def _model_label(model: BaseChatModel) -> str:
    return str(getattr(model, "model", None) or getattr(model, "model_name", None) or type(model).__name__)


def _retry_turns(problems: list[str], previous: BaseModel | None) -> list[BaseMessage]:
    """The rejected answer as an assistant turn, then the problems as a user turn.

    Keeping user/assistant turns alternating suits every provider; some reject two user turns in a row.
    """
    shown = json.dumps(previous.model_dump(mode="json"), ensure_ascii=False)[:6000] if previous else "(unparseable)"
    bullet_list = "\n".join(f"- {p}" for p in problems[:12])
    return [
        AIMessage(shown),
        HumanMessage(
            "Your previous answer (above) was rejected by validation:\n"
            f"{bullet_list}\n\n"
            "Return a corrected, complete answer in the same format. Fix only what the problems list."
        ),
    ]


def structured_call(
    factory: LLMFactory,
    purpose: Purpose,
    schema: type[T],
    messages: Sequence[BaseMessage],
    *,
    validate: Callable[[T], list[str]] | None = None,
    label: str = "",
) -> T:
    """Invoke a model for `schema` with validation-feedback retries and a fallback model."""
    candidates = [factory.for_purpose(purpose)]
    if (fallback := factory.fallback(purpose)) is not None:
        candidates.append(fallback)
    problems_seen: list[str] = []
    last_parsed: T | None = None
    for index, model in enumerate(candidates):
        runnable = model.with_structured_output(schema, method=_structured_method(model), include_raw=True)
        conversation = list(messages)
        for _attempt in range(factory.settings.llm_attempts):
            try:
                result = runnable.invoke(conversation)
            except Exception as exc:  # provider/network error (SDK already retried transient ones)
                if index == 0:
                    raise_if_fatal(exc, model)
                problems_seen.append(f"{_model_label(model)} raised {type(exc).__name__}: {str(exc)[:200]}")
                break  # move on to the fallback model
            parsed = result.get("parsed")
            if parsed is None:
                problems = [f"output did not match the schema ({str(result.get('parsing_error'))[:300]})"]
            else:
                last_parsed = parsed
                problems = validate(parsed) if validate else []
            if not problems:
                return parsed
            problems_seen.extend(problems)
            conversation = [*messages, *_retry_turns(problems, parsed)]
    raise StructuredOutputError(label or schema.__name__, problems_seen, last_parsed)
