# Architecture notes

This document is the detailed companion to the README: the graph state field by field, what each
node reads and writes, and the reasoning behind the main design choices.

## Division of labour

| The model decides | Code decides |
|---|---|
| How to read the request (role, place, ambiguity) and which questions to ask | Whether a question is *blocking*. Guaranteed questions for a missing role or location, and no repeats. |
| Title variants, relevance keywords, other spellings of the place | Country, location and scope (they come from the request, the plan review and broadening) |
| Which searches to run: titles, pages, approved spellings | The search budget per round, the date window, the radius, and when to stop |
| Whether each posting is relevant; its seniority, work mode, skills and pay period | Dedupe, the pre-filter, period normalisation, FX, every statistic, every confidence grade |
| The wording of the brief, which facts to cite, the outlook rating | That every number is traceable, the salary band values, and the assembly of JSON and Markdown |

The reasoning: models are good at reading messy text and bad at arithmetic, while code is the opposite. Every
number a client sees is computed by code and quoted by the model, and a validator checks the quote.

## State, field by field

`ScoutState` (`talent_scout/state.py`) is a `TypedDict`. Fields marked **(reducer)** accumulate across updates
and across parallel branches. All other fields are overwritten by the last node that writes them. Domain
values are Pydantic models from `schemas.py`, and the checkpoint serializer allow-lists them.

### Input
| Field | Type | Meaning |
|---|---|---|
| `raw_request` | `str` | The request as typed, e.g. `"Engineer, Texas"`. |
| `form_details` | `dict[str, str]` | Optional structured inputs from the CLI flags or the UI form: `seniority`, `work_mode`, `currency`. |
| `run_options` | `dict` | How the run was started (`user_id`, `review_plan`). `resume()` reuses it, so a run resumed later behaves the same. |

### Intake and clarification (pause 1)
| Field | Type | Meaning |
|---|---|---|
| `request` | `HiringRequest` | The current interpretation: role, location, scope, country, broader location, seniority, work mode, currency (+ its source), assumptions. It is re-derived after every answer. |
| `pending_questions` | `list[ClarifyingQuestion]` | When non-empty, `route_after_intake` sends the run to the `clarify` pause. |
| `clarifications` | `list[QA]` **(reducer: append)** | Every question asked and the answer given, by round. |
| `clarify_rounds` | `int` | Pauses used so far, capped by `max_clarify_rounds` (2). |

### Planning (optional pause 2)
| Field | Type | Meaning |
|---|---|---|
| `plan` | `SearchPlan` | What to fetch: country, title variants, relevance/exclude keywords, location + approved spellings, scope, radius, date window, target, full-text flag, broaden level. The user (edit) and `broaden` both rewrite it. |
| `plan_status` | `"draft" \| "approved" \| "revise"` | The outcome of the review; `revise` routes back to `plan_search`. |
| `plan_feedback` | `str \| None` | The user's free-text change request, passed to the planner. |
| `plan_revisions` | `int` | Re-plans used, capped at 2. |
| `plan_review_log` | `list[str]` **(reducer: append)** | What happened at each review: approved, edited (with the changes), or sent back. |

### Gathering loop
| Field | Type | Meaning |
|---|---|---|
| `messages` | `list[AnyMessage]` **(reducer: `add_messages`)** | The tool-calling transcript of the current fetch round. `broaden` clears it with `RemoveMessage(REMOVE_ALL_MESSAGES)`. |
| `allowed_tool_calls` | `list[str]` | The tool-call ids inside this round's search budget. The tool refuses any other id, so a model that over-calls cannot overspend. |
| `gather_turns` | `int` | Model turns in this round. A hard stop at 6. |
| `fetch_round` | `int` | 0 for the first fetch; 1–2 for the broadening retries. |
| `postings` | `dict[str, Posting]` **(reducer: merge by id)** | Every advert fetched, keyed by Adzuna id. Parallel tool calls write disjoint keys. |
| `search_log` | `list[SearchCall]` **(reducer: append)** | An audit record of every API call: query, place, page, counts, Adzuna total, cache hit, error. |
| `broaden_log` | `list[BroadenStep]` **(reducer: append)** | What each broadening retry changed. |

### Per-posting analysis
| Field | Type | Meaning |
|---|---|---|
| `candidate_ids` | `list[str]` | Deduped and pre-filtered posting ids, newest first, capped at 400. |
| `dedupe` | `DedupeReport` | The funnel: fetched → near-duplicates removed → pre-filter rejected → capped → candidates. |
| `extractions` | `dict[str, PostingExtraction]` **(reducer: merge by id)** | Model tags per posting (relevant, seniority, work mode, skills, pay period, source = model or lexicon). The parallel `analyse_batch` branches merge here. |
| `coverage` | `list[CoverageCheck]` **(reducer: append)** | Each "enough postings?" decision: candidates, analysed, relevant, threshold, searches made and failed. |

### Output
| Field | Type | Meaning |
|---|---|---|
| `facts` | `FactSheet` | `MarketStats` (all computed statistics) plus numbered, graded `Fact`s (D = demand, C = compensation, S = skills). |
| `brief` | `MarketBrief` | The deliverable (JSON). |
| `brief_markdown` | `str` | The same brief rendered for a client email or document. |
| `notes` | `list[RunNote]` **(reducer: append)** | Warnings and assumptions raised along the way, e.g. "request read by the fallback parser". |
| `status` | `"running" \| "done" \| "stopped"` | Run status. |

`analyse_batch` does not read `ScoutState`. It receives a private `BatchInput` (postings, batch number, role,
seniority, fetch round) through `Send`, so parallel branches never contend for shared fields.

Per-invocation options (`user_id`, `review_plan`) are the graph's **runtime context** (`RunOptions`,
`context_schema`). Nodes and routing functions read them from `Runtime[RunOptions]`.

## Node notes

**intake.** One structured call (`RequestInterpretation`). `resolve_request` then applies deterministic rules:
- country validation against Adzuna's 19 markets;
- currency priority: explicit request > saved preference > local currency (an explicit choice is saved);
- default assumptions.

`blocking_questions` adds guaranteed questions when the model forgot to ask about a missing role or location,
drops questions already asked, and keeps at most 3. With no rounds left, the prompt tells the model to resolve
everything itself and record its assumptions.

**clarify.** Everything before `interrupt()` re-runs on resume, so the node is pure up to that point. Answers
can arrive as a list (by position), a dict (by index or field) or one free-text string.

**plan_search / review_plan.** `to_plan` enforces the guard-rails:
- the requested role is always one of the title variants;
- geography comes from the request;
- radius, window and target are clamped.

`apply_edits` accepts only known fields, clamps numbers, and clears the approved spellings when the place changes.

**gather + tools.**
- The first turn gets a round instruction: the plan, the budget, the searches already made and the relevant count so far.
- The model answers with parallel `search_jobs` calls, and `ToolNode` executes them.
- Each call returns a `Command` that writes postings and an audit record straight into state. The model sees
  only a one-line summary with sample titles, never the full postings, which keeps the loop cheap.
- If the model errors or makes no calls, a deterministic set of planned searches runs instead.

**collect.**
- Dedupe key: normalised title + normalised employer (or a description fingerprint when the employer
  is missing) + place. The newest posting is kept.
- The pre-filter is lenient: the title contains any relevance keyword and no exclude keyword.

**analyse_batch.**
- 25 postings per batch, with ids validated. If more than 10% are missing or unknown, the batch is retried
  with feedback.
- The last schema-valid answer is salvaged. Anything still untagged falls back to the lexicon.
- Batches run in parallel (`Send`), 4 at a time (`max_concurrency`).
- Analysis runs inside the fetch loop, so the "enough?" decision counts postings the model has confirmed
  as relevant, not raw search hits.

**compute_facts.** Pure functions in `analytics/`. Facts from a widened search, from Adzuna's own count, or
from keyword-fallback tagging are capped at Medium.

**write_brief.** One structured call (`BriefDraft`) at medium effort, then `validate_draft`. Rejected drafts are
retried with the problems listed, then tried on the fallback model, then salvaged, then replaced by the
template. `assemble` computes everything numeric in the output:
- insight confidence and postings;
- the salary band values from the percentiles;
- the skill shares;
- the run notes and sources.

## Persistence

| What | Where | Used for |
|---|---|---|
| Checkpointer | `SqliteSaver` → `.scout/checkpoints.sqlite` (tests: `InMemorySaver`) | Every super-step, by `thread_id`; pause/resume across processes (CLI `--resume`, UI reload) |
| Store | `SqliteStore` → `.scout/memory.sqlite` (tests: `InMemoryStore`) | Long-term, cross-thread memory: `("users", user_id, "preferences") / "defaults"` → `{"currency": "USD"}` |
| Response cache | `.scout/cache/*.json` (12 h TTL) | Avoids re-spending Adzuna calls on identical searches; keyed without credentials |

## Reliability

| Layer | Mechanism |
|---|---|
| Adzuna HTTP | Sliding-window rate limiter (20/min); retries on 429/5xx/timeouts/transport errors with exponential backoff + jitter, honouring `Retry-After` (4 attempts); 401/403/410 fail fast as credential errors; 400 is not retried |
| Search loop | Per-round search budget (8) and turn cap (6); failed searches logged and reported to the model; all failed → insufficient-data brief |
| Model provider | Any LangChain chat-model provider; picked from the API key present (`config.PROVIDERS`) or `SCOUT_MODEL`. Provider-specific options live in one method, `LLMFactory._options` |
| Model transport | SDK retries for transient errors (`max_retries=3`), 180 s timeout, `max_tokens` 16k where the API needs it (Claude, DeepSeek) |
| Model output | Native JSON-schema output on Claude, Gemini and Ollama, forced tool calling elsewhere; semantic validators; feedback retries (3, with the rejected answer replayed as the model's turn so turns alternate) → fallback model → salvage → deterministic fallback per node |
| Refusals | Claude API server-side fallbacks (beta), configurable |
| Configuration errors | Missing key or integration package → reported before the run starts. Bad key / unknown model (401, 403, 404 or "API key not valid", across SDKs) / rejected beta / Ollama not running → `LLMConfigurationError` with a clear message, never silent degradation |
