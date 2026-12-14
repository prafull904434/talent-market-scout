# Talent Market Scout: write-up

## Architecture

The agent is one LangGraph `StateGraph` with twelve nodes over a typed state. Nodes are plain functions;
their outside dependencies (the model factory, the Adzuna client, FX, the clock) are injected, so every path
can be tested offline. The model is provider-neutral: whichever key is in `.env` (Claude, OpenAI, Gemini, Mistral,
Groq, DeepSeek, xAI, OpenRouter) selects the provider, or a local Ollama model runs with no key. The few
provider-specific options sit in one method.

**The split between model and code is the core design decision.** The model does what needs reading or judgement:
- interpreting the request;
- planning the title variants;
- running the search (it calls `search_jobs`, a LangChain `@tool` bound to the model, and chooses titles,
  pages and approved spellings);
- tagging each posting: relevant? seniority, work mode, skills, pay period;
- writing the brief.

Code does everything that must be right:
- geography and the search budget;
- dedupe;
- annualising pay and converting currency;
- every statistic and every confidence grade.

`compute_facts` turns the statistics into numbered facts. The brief writer must cite a fact for each insight, and
a validator rejects any number that does not appear in the cited facts. Each model step uses Pydantic structured
output with semantic validation. A failure is retried with the specific problems listed, then tried on a fallback
model, then handled by a deterministic fallback (heuristic parser, default plan, keyword tagging, template brief),
so the run always ends with a brief whose `status` and warnings say how it was produced.

The two required decisions are conditional edges:
- **Clarify or not**: `route_after_intake`.
- **Enough relevant postings or broaden again**: `route_after_assess`. The threshold is 40 model-confirmed
  postings. Broadening follows a deterministic ladder at most twice: first wider matching in the same place,
  then a wider place. After that the run continues and the brief says so.

Postings are tagged in parallel batches of 25 through the `Send` API, so 200+ postings cost a few concurrent calls
rather than one huge prompt. Tagging happens inside the fetch loop, so "enough?" counts postings the model has
confirmed as relevant, not raw search hits.

## Human in the loop

There are two pauses, both `interrupt()` calls resumed with `Command(resume=...)` on the same `thread_id`:

1. **Clarify.** It asks only when the answer changes which postings are fetched: an ambiguous profession, an
   ambiguous search area, or an unsupported market. It asks at most 3 questions per round and at most 2 rounds.
   Code guarantees that a missing role or location gets asked and that nothing is asked twice. A vague answer
   means "no preference"; the agent then proceeds and writes its assumption into the brief.
2. **Plan review** (optional). Nothing is fetched until the user approves. The user can edit fields directly or
   describe a change, which sends the plan back to the planner.

A SQLite checkpointer makes a pause durable. The CLI can be killed at a question and resumed later with
`--resume`, and the web UI keeps the thread id in the URL, so a reload returns to the same pause. A LangGraph Store
remembers each user's currency preference across runs.

## Failure modes (honest)

- **Snippets.** Adzuna returns about 500 characters of each ad. Skills listed later are undercounted, and
  seniority and work mode are often unknown. The brief states this.
- **Demand is not supply.** The hiring outlook reads demand signals: volume, velocity, employer count,
  seniority mix, pay. A role can look Favourable on demand and still be hard to fill if candidates are scarce.
- **Pay heuristics.** Periods are inferred from magnitude bands per currency and from stated periods. An
  unusual figure, such as a monthly salary in a high-pay band, can be misread. Midpoints of wide ranges hide
  the spread. Pay is not adjusted for the seniority mix.
- **Model tagging is not audited.** Relevance and skill tags come from the model without a labelled
  evaluation set. A systematic mis-tag would flow into the statistics, and the confidence tags only reflect
  sample size.
- **Correct numbers, misleading framing.** The validator guarantees traceable numbers, not sound
  interpretation. The model could still draw a causal conclusion that the data does not support.
- **Source coverage.** Adzuna's coverage differs by market and sector. Cross-board duplicates with different
  titles or employer names can survive dedupe, and Adzuna's own match count is approximate.
- **Recall.** Title-only search, plus a lenient keyword pre-filter, can miss ads with unusual titles.

## What's next

1. **An evaluation set.** About 300 hand-labelled postings across 3 markets, to measure relevance and
   skill-tagging accuracy per model, and to choose the cheapest model that holds quality, for example tagging
   with Haiku.
2. **Richer evidence.** Full descriptions from a licensed source; a second jobs API to cross-check counts; a
   supply signal (applicants per ad, or profile counts) so the outlook rests on both sides of the market.
3. **Better pay modelling.** Pay split by seniority, ranges kept as intervals instead of midpoints, and
   period detection learned from labelled examples.
4. **A third pause.** Let the user edit or approve the brief, and feed those edits back into the prompts.
5. **Operations.** Postgres checkpointer and store for a shared deployment, token and cost tracking in the run
   notes, LangSmith traces, and caching tags across runs.
