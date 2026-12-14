"""Runtime configuration: environment variables, model selection and agent knobs.

Everything tunable lives here so the graph code reads as logic, not constants.
Values come from the process environment, with `.env` in the project root as a
fallback (real environment variables always win).

The language model is provider-neutral: whichever provider's API key is present
is used (see `PROVIDERS`), and `SCOUT_MODEL` can name any provider LangChain's
`init_chat_model` supports.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Provider:
    """A model provider the agent can pick up from an API key in the environment."""

    id: str  # LangChain provider id, as in "<id>:<model>"
    label: str
    key_vars: tuple[str, ...]  # any one of these holds the API key; empty = runs locally, no key
    module: str  # LangChain integration module
    package: str  # pip package that provides it
    model: str | None  # default model; None = the provider hosts many, so SCOUT_MODEL must name one
    fallback: str | None = None  # default fallback model of the same provider
    extra: str | None = None  # pyproject extra that installs the package (None = installed by default)
    models_url: str = ""


# Checked in this order when no SCOUT_MODEL is set: the first provider with a key wins.
PROVIDERS: tuple[Provider, ...] = (
    Provider("anthropic", "Anthropic (Claude)", ("ANTHROPIC_API_KEY",), "langchain_anthropic", "langchain-anthropic",
             "claude-opus-5-5", fallback="claude-sonnet-5-5",
             models_url="https://platform.claude.com/docs/en/about-claude/models/overview"),
    Provider("openai", "OpenAI", ("OPENAI_API_KEY",), "langchain_openai", "langchain-openai", "gpt-6.1-terra",
             models_url="https://developers.openai.com/api/docs/models"),
    Provider("google_genai", "Google Gemini", ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "langchain_google_genai",
             "langchain-google-genai", "gemini-flash-latest", models_url="https://aistudio.google.com/docs/models"),
    Provider("mistralai", "Mistral", ("MISTRAL_API_KEY",), "langchain_mistralai", "langchain-mistralai",
             "mistral-medium-latest", extra="mistral",
             models_url="https://docs.mistral.ai/getting-started/models/models_overview/"),
    Provider("groq", "Groq", ("GROQ_API_KEY",), "langchain_groq", "langchain-groq", "openai/gpt-oss-120b",
             extra="groq", models_url="https://console.groq.com/docs/models"),
    Provider("deepseek", "DeepSeek", ("DEEPSEEK_API_KEY",), "langchain_deepseek", "langchain-deepseek",
             "deepseek-flash", extra="deepseek", models_url="https://api-docs.deepseek.com/quick_start/pricing"),
    Provider("xai", "xAI (Grok)", ("XAI_API_KEY",), "langchain_xai", "langchain-xai", "grok-4.7", extra="xai",
             models_url="https://docs.grok.com/docs/models"),
    Provider("openrouter", "OpenRouter", ("OPENROUTER_API_KEY",), "langchain_openrouter", "langchain-openrouter",
             None, extra="openrouter", models_url="https://openrouter.ai/models"),
    Provider("ollama", "Ollama (local)", (), "langchain_ollama", "langchain-ollama", None, extra="ollama",
             models_url="https://ollama.com/library"),
)
PROVIDER_BY_ID = {p.id: p for p in PROVIDERS}
DEFAULT_MODEL = "anthropic:claude-opus-5-5"

# Friendly names accepted in SCOUT_MODEL, e.g. SCOUT_MODEL=gemini or gemini:gemini-3.6-flash.
_PROVIDER_ALIASES = {"claude": "anthropic", "gpt": "openai", "chatgpt": "openai", "gemini": "google_genai",
                     "google": "google_genai", "mistral": "mistralai", "grok": "xai"}
# Bare model names (SCOUT_MODEL=claude-sonnet-5-5) are matched to a provider by prefix.
_MODEL_PREFIXES = {"claude": "anthropic", "gpt-": "openai", "chatgpt": "openai", "o1": "openai", "o3": "openai",
                   "o4": "openai", "gemini": "google_genai", "mistral": "mistralai", "magistral": "mistralai",
                   "ministral": "mistralai", "codestral": "mistralai", "devstral": "mistralai",
                   "deepseek": "deepseek", "grok": "xai"}


def _env(name: str) -> str | None:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else None


def _int(name: str, default: int) -> int:
    try:
        return int(_env(name) or default)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(_env(name) or default)
    except ValueError:
        return default


def has_key(provider: Provider) -> bool:
    return any(_env(var) for var in provider.key_vars)


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _langchain_module(provider_id: str) -> str | None:
    """Integration module for providers outside PROVIDERS, from LangChain's own table (private, so optional)."""
    try:
        from langchain.chat_models import base

        entry = getattr(base, "_BUILTIN_PROVIDERS", {}).get(provider_id)
    except ImportError:
        return None
    return entry[0].split(".")[0] if entry else None


def resolve_model(spec: str) -> str:
    """Normalise a model setting to "<provider>:<model>".

    Accepts "<provider>:<model>" (provider aliases such as gemini/claude/mistral allowed), a bare provider
    name for its default model ("gemini"), or a bare model name whose provider is clear from its prefix
    ("claude-sonnet-5-5"). Anything else is returned unchanged and reported by `Settings.problems()`.
    """
    spec = spec.strip()
    head, sep, rest = spec.partition(":")
    provider_id = _PROVIDER_ALIASES.get(head.lower(), head.lower())
    if sep and (provider_id in PROVIDER_BY_ID or _langchain_module(provider_id)):
        return f"{provider_id}:{rest.strip()}"
    if not sep and provider_id in PROVIDER_BY_ID:
        return f"{provider_id}:{PROVIDER_BY_ID[provider_id].model or ''}"
    for prefix, inferred in _MODEL_PREFIXES.items():
        if spec.lower().startswith(prefix):
            return f"{inferred}:{spec}"
    return spec


def _default_model() -> str:
    if explicit := _env("SCOUT_MODEL"):
        return resolve_model(explicit)
    for provider in PROVIDERS:
        if provider.key_vars and has_key(provider):
            return f"{provider.id}:{provider.model or ''}"
    return DEFAULT_MODEL


def _default_fallback(primary: str) -> str | None:
    explicit = _env("SCOUT_FALLBACK_MODEL")
    if explicit:
        return None if explicit.lower() == "none" else resolve_model(explicit)
    # A different model of the same provider covers outages/overload of the primary.
    provider_id, _, name = primary.partition(":")
    provider = PROVIDER_BY_ID.get(provider_id)
    if provider and provider.fallback and name != provider.fallback:
        return f"{provider.id}:{provider.fallback}"
    return None


def _model_problems(spec: str, setting: str) -> list[str]:
    """Why `spec` cannot be built here: unknown provider, integration package missing, key missing."""
    provider_id, sep, name = spec.partition(":")
    provider = PROVIDER_BY_ID.get(provider_id)
    module = provider.module if provider else _langchain_module(provider_id) if sep else None
    if module is None:
        return [f"{setting}={spec!r} does not name a model provider. Write it as <provider>:<model>, "
                f"e.g. google_genai:gemini-flash-latest or anthropic:claude-opus-5-5."]
    label = provider.label if provider else provider_id
    issues = []
    if not name:
        where = f" (see {provider.models_url})" if provider and provider.models_url else ""
        issues.append(f"{label} serves many models, so name one: {setting}={provider_id}:<model>{where}.")
    if not _installed(module):
        package = provider.package if provider else module.replace("_", "-")
        extra = f' (or pip install -e ".[{provider.extra}]")' if provider and provider.extra else ""
        issues.append(f"{label} needs the {package} package: pip install {package}{extra}.")
    if provider and provider.key_vars and not has_key(provider):
        issues.append(f"{setting} uses {label} but {' or '.join(provider.key_vars)} is not set in .env.")
    return issues


def _no_key_message() -> str:
    keys = [p.key_vars[0] for p in PROVIDERS if p.key_vars]
    return ("No language-model API key found. Put the key of the provider you use in .env - one of "
            f"{', '.join(keys[:-1])} or {keys[-1]} - or set SCOUT_MODEL=ollama:<model> to use a local Ollama model.")


@dataclass(frozen=True)
class Settings:
    """All configuration for one agent process."""

    adzuna_app_id: str | None = None
    adzuna_app_key: str | None = None

    # "<provider>:<model>" strings understood by langchain's init_chat_model (see PROVIDERS).
    model: str = DEFAULT_MODEL
    extraction_model: str = DEFAULT_MODEL
    fallback_model: str | None = "anthropic:claude-sonnet-5-5"
    # Claude API refusal fallbacks (beta): a request declined by the primary model's safety
    # classifiers is re-served by a recommended fallback model inside the same call. Anthropic only.
    server_fallbacks: bool = True
    ollama_num_ctx: int = 16384  # context window for local Ollama models (Ollama's own default is small)

    # --- Routing thresholds (the two decisions the graph makes) -------------
    # "Enough postings?": below this many LLM-confirmed relevant postings we broaden.
    # 40 keeps the worst-case 95% margin of error on a share at about ±15 points.
    min_relevant_postings: int = 40
    max_broaden_retries: int = 2  # spec: broaden at most twice
    # "Request clear?": how many times we may pause to ask before proceeding on assumptions.
    max_clarify_rounds: int = 2
    max_plan_revisions: int = 2

    # --- Gathering ---------------------------------------------------------
    target_postings: int = 150
    max_searches_per_round: int = 8
    max_gather_turns: int = 6  # LLM turns per fetch round (hard stop for the tool loop)

    # --- Analysis ------------------------------------------------------------
    batch_size: int = 25
    max_postings_analysed: int = 400
    analysis_concurrency: int = 4

    # --- LLM transport -------------------------------------------------------
    llm_max_tokens: int = 16000
    llm_timeout_s: float = 180.0
    llm_attempts: int = 3  # validation-feedback attempts per model before falling back

    # --- Adzuna transport ----------------------------------------------------
    adzuna_timeout_s: float = 20.0
    adzuna_max_attempts: int = 4
    adzuna_requests_per_minute: int = 20
    cache_ttl_hours: float = 12.0

    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / ".scout")

    @classmethod
    def from_env(cls) -> Settings:
        model = _default_model()
        data_dir = Path(_env("SCOUT_DATA_DIR") or PROJECT_ROOT / ".scout")
        return cls(
            adzuna_app_id=_env("ADZUNA_APP_ID"),
            adzuna_app_key=_env("ADZUNA_APP_KEY"),
            model=model,
            extraction_model=resolve_model(extraction) if (extraction := _env("SCOUT_EXTRACTION_MODEL")) else model,
            fallback_model=_default_fallback(model),
            server_fallbacks=(_env("SCOUT_SERVER_FALLBACKS") or "on").lower() not in {"0", "off", "false", "no"},
            ollama_num_ctx=_int("SCOUT_OLLAMA_NUM_CTX", 16384),
            min_relevant_postings=_int("SCOUT_MIN_RELEVANT_POSTINGS", 40),
            target_postings=_int("SCOUT_TARGET_POSTINGS", 150),
            batch_size=max(5, _int("SCOUT_BATCH_SIZE", 25)),
            max_postings_analysed=_int("SCOUT_MAX_POSTINGS_ANALYSED", 400),
            analysis_concurrency=max(1, _int("SCOUT_ANALYSIS_CONCURRENCY", 4)),
            cache_ttl_hours=_float("SCOUT_CACHE_TTL_HOURS", 12.0),
            adzuna_requests_per_minute=_int("SCOUT_ADZUNA_REQUESTS_PER_MINUTE", 20),
            data_dir=data_dir,
        )

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    def problems(self) -> list[str]:
        """Human-readable configuration errors that would stop a run."""
        issues = []
        if not (self.adzuna_app_id and self.adzuna_app_key):
            issues.append(
                "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set (free key: https://developer.adzuna.com/)."
            )
        if not _env("SCOUT_MODEL") and not any(has_key(p) for p in PROVIDERS):
            return [*issues, _no_key_message()]
        issues += _model_problems(self.model, "SCOUT_MODEL")
        if self.extraction_model != self.model:
            issues += _model_problems(self.extraction_model, "SCOUT_EXTRACTION_MODEL")
        if self.fallback_model and self.fallback_model not in (self.model, self.extraction_model):
            issues += _model_problems(self.fallback_model, "SCOUT_FALLBACK_MODEL")
        return list(dict.fromkeys(issues))  # same problem from two settings -> report once

    def model_summary(self) -> str:
        """Which provider and models a run uses, e.g. "Google Gemini · gemini-flash-latest"."""
        provider_id, _, name = self.model.partition(":")
        label = PROVIDER_BY_ID[provider_id].label if provider_id in PROVIDER_BY_ID else provider_id
        extras = [f"tagging {self.extraction_model}" if self.extraction_model != self.model else "",
                  f"fallback {self.fallback_model}" if self.fallback_model else ""]
        detail = "; ".join(extra for extra in extras if extra)
        return f"{label} · {name or '?'}" + (f" ({detail})" if detail else "")
