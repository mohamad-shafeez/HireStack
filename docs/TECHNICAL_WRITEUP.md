# HireStack — Technical Write-Up

**Tagline:** *Talent market intelligence before the job ad.*

## 1. Architecture

HireStack is a LangGraph-orchestrated talent market research agent backed by FastAPI, SQLite, Google Gemini (primary LLM), Groq Cloud (optional fallback LLM), Adzuna Jobs API v1 (real job postings), and a standalone HTML/CSS/JS frontend.

The core architectural boundary separates **language reasoning** from **deterministic math**:
- **LLMs (Gemini primary, Groq fallback)** handle ambiguity detection, search-plan drafting, model-directed tool calling (`search_jobs`), per-batch skill extraction from snippets, existing-JD skill extraction, and 2–3 sentence executive summaries.
- **Pure Python services** handle posting normalization, 3-tier deduplication, relevance filtering, demand/recency metrics, compensation statistics, alias-normalized skill counting, per-insight confidence scoring, posting-side hiring outlook, Feature A title/work-mode breakdowns, Feature B JD gap comparisons, and `MarketBrief` validation.

Because Python locks every numeric metric and filters every `evidence_id` against retained postings, the LLM cannot alter computed statistics or invent untraceable findings.

## 2. Graph and State Design

LangGraph was chosen because HireStack requires stateful cycles (clarification rounds and bounded search expansion), mid-run human pauses, model-directed tool loops, and dynamic parallel fan-out.

`AgentState` (`app/graph/state.py`) is an explicit `TypedDict` tracking intake data, clarification history, the approved `SearchPlan`, search attempts/coverage, retained `JobPosting` records, parallel `batch_results`, deterministic `MarketMetrics`, Feature A/B outputs, the validated `MarketBrief`, and trace metadata. Parallel-safe reducers (`_merge_batch_results`, `_merge_unique_strings`, `operator.add`) ensure concurrent `Send` workers never overwrite or duplicate each other's outputs.

Key graph mechanisms:
- **Model-directed tool calling:** `search_jobs` is registered as a LangChain `@tool` bound to the chat model and executed through LangGraph's `ToolNode` (`search_agent <-> execute_search_tools`), with an explicit `expansion_attempt_count <= 2` cap when coverage is below threshold.
- **Parallel batch analysis (`Send`):** Retained postings (including >200-posting datasets) are split into bounded chunks (`ANALYSIS_BATCH_SIZE=50`) and fanned out via `langgraph.types.Send("analyze_skill_batch", BatchWorkerState)` with concurrency capped at `ANALYSIS_MAX_CONCURRENCY=4`.
- **Glass-Box execution trace:** `RunManager` runs the compiled graph via `graph.stream(..., stream_mode="updates")`, capturing real node executions, `__interrupt__` pauses, `Command(resume=...)` resumptions, measured durations, and sanitized before/after state diffs into SQLite (`run_trace_events`).
- **Evidence-backed reporting:** Every insight and skill links to exact `posting_id`s from that run, exposed via run-scoped `/api/runs/{run_id}/evidence` endpoints and clickable dashboard drawers.

## 3. Human-in-the-Loop (HITL)

HireStack uses LangGraph's native `interrupt()` and `Command(resume=...)` backed by `MemorySaver` (`thread_id == run_id`):
1. **Ambiguity clarification pause:** If `assess_clarity` detects a broad role or location (e.g., *"Engineer in Texas"*), `clarify_with_user` pauses via `interrupt()`, returns 1–3 targeted questions, and resumes on the exact same thread (capped at `MAX_CLARIFICATION_ROUNDS=2`). Clear requests (e.g., *"Data Analyst in Bangalore"*) skip this pause automatically.
2. **Search-plan approval pause:** Before any Adzuna API call runs, `approve_search_plan` pauses via `interrupt()` so the user can approve, edit and approve, or reject the proposed titles, location, and date window.

## 4. Failure Modes & Handling

- **Upstream jobs API errors:** `AdzunaClient` retries transient 429 (`Retry-After`), 5xx, and timeout errors within a bounded limit, never retries 400/401/403, preserves partial pages when later pages fail, and reports `search_failed` or `search_completed_with_limitations` without fabricating postings.
- **Noisy or missing salary data:** Non-predicted salaries (`salary_is_predicted=False`) are strictly separated from Adzuna-predicted (`True`) and unknown-provenance (`None`) entries. Mixed currencies, unknown periods, and single-sided ranges are excluded rather than guessed; zero comparable salaries yield `null` stats with clear explanations.
- **LLM failures & hallucinations:** Unknown `posting_id`s returned during skill extraction are discarded; failed skill batches degrade gracefully into partial coverage rather than crashing. Brief synthesis follows a 4-stage chain: `primary_llm` (Gemini) -> bounded retry -> `fallback_llm` (Groq) -> `deterministic_fallback` (pure Python).
- **Privacy & security:** Credentials live strictly in `SecretStr` settings, are scrubbed by `SecretRedactionFilter`, and are never stored in SQLite, LangGraph `Store`, or trace diffs. Full private `existing_jd` text is never persisted in user preferences or traces.

## 5. What Would Be Improved with More Time

- **Durable checkpointing and preference storage:** Both `MemorySaver` and LangGraph's `InMemoryStore` are process-local in the installed LangGraph distribution (`langgraph.store.sqlite` / `langgraph-checkpoint-sqlite` are not bundled). Moving to PostgreSQL-backed `PostgresSaver` and `PostgresStore` would preserve paused HITL threads and user preferences across restarts and multi-worker deployments.
- **Full-page JD ingestion & multi-board coverage:** Adzuna often returns snippet-length descriptions, which can undercount skills. Adding a secondary job-board adapter and full-description fetching (where legally permitted) would raise skill recall and salary coverage.
- **Candidate-supply signals:** Current hiring outlook measures posting-side employer demand only; combining posting velocity with supply-side labor benchmarks would produce true time-to-hire estimates.
