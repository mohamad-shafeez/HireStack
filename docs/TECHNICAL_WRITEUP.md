# HireStack — Technical Write-Up

**Tagline:** *Talent market intelligence before the job ad.*

## 1. Architecture

HireStack is a LangGraph-orchestrated talent market research agent backed by FastAPI, SQLite, Google Gemini (primary LLM), Groq Cloud (optional fallback), Adzuna Jobs API v1 (real job postings), and a vanilla HTML/CSS/JS frontend.

A strict boundary separates **language reasoning** from **deterministic math**:
- **LLMs (Gemini primary, Groq fallback)** handle ambiguity assessment, search-plan drafting, model-directed `@tool` calling (`search_jobs`), per-batch snippet skill extraction, existing-JD skill parsing, and 2–3 sentence executive summaries.
- **Pure Python services** handle Adzuna normalization (verified endpoint currency, explicit-only pay periods, conservative work-mode detection), 3-tier deduplication, relevance filtering, demand/recency metrics, compensation percentiles, alias-normalized skill counting, per-insight confidence scoring, posting-side hiring outlook, Feature A breakdowns, Feature B JD audits, numeric validation (`validate_narrative_numbers`), and `MarketBrief` checks.

Because Python locks every numeric metric and filters `evidence_id`s against retained postings, the LLM cannot alter computed statistics or invent untraceable findings.

## 2. Graph and State Design

LangGraph powers HireStack's cyclic clarification/expansion loops, mid-run human pauses, tool-calling agent, and parallel fan-out. `AgentState` (`app/graph/state.py`) uses parallel-safe reducers (`_merge_batch_results`, `_merge_unique_strings`, `operator.add`) so concurrent workers never overwrite each other:
- **Model-directed tool calling:** `search_jobs` is bound via LangChain `@tool` in a `search_agent <-> ToolNode` loop, capped at `expansion_attempt_count <= 2` when coverage falls short.
- **Parallel batch analysis (`Send`):** Retained postings (including 200+ posting datasets) split into bounded chunks (`ANALYSIS_BATCH_SIZE`) fanned out via `langgraph.types.Send("analyze_skill_batch", BatchWorkerState)` under `ANALYSIS_MAX_CONCURRENCY`.
- **Glass-Box execution trace:** `RunManager` streams `graph.stream(..., stream_mode="updates")`, logging real node durations, interrupts, and sanitized state diffs into SQLite (`run_trace_events`).
- **Evidence provenance:** Insights and skills link to exact run `posting_id`s via `/api/runs/{run_id}/evidence` and clickable dashboard drawers.

## 3. Human-in-the-Loop (HITL)

Using LangGraph `interrupt()` and `Command(resume=...)` with `MemorySaver` (`thread_id == run_id`):
1. **Ambiguity clarification pause:** Broad requests (e.g., *"Engineer in Texas"*) pause in `clarify_with_user` with 1–3 questions and resume on the same thread (max `MAX_CLARIFICATION_ROUNDS=2`); clear requests (*"Data Analyst in Bangalore"*) skip this pause.
2. **Search-plan approval pause:** Before querying Adzuna, `approve_search_plan` lets recruiters approve, edit titles/location/dates, or reject the run.

## 4. Failure Modes & Handling

- **Jobs API errors:** `AdzunaClient` retries bounded 429 (`Retry-After`), 5xx, and timeouts; never retries 400/401/403; preserves partial pages; and reports limitations without fabricating postings.
- **Noisy or missing salaries:** Local currency derives from verified Adzuna country endpoints, periods are explicit-only (never guessed), Adzuna-predicted/unknown salaries stay excluded from employer-disclosed percentiles, mixed currencies/incomplete ranges are excluded, and `< 3` comparable observations suppress headline salary bands.
- **LLM failures & hallucinations:** Unknown `posting_id`s are discarded; unsupported prose numbers trigger retry or deterministic replacement (`validate_narrative_numbers`); brief synthesis degrades through `primary_llm` -> retry -> `fallback_llm` -> deterministic Python fallback.
- **Privacy & security:** API keys use `SecretStr` and `SecretRedactionFilter`, and are excluded from SQLite, `InMemoryStore`, and trace diffs.

## 5. What Would Be Improved with More Time

- **Durable checkpointing & preference store:** Installed `langgraph==1.3.3` bundles in-memory `MemorySaver` and `InMemoryStore` only; migrating to PostgreSQL (`PostgresSaver` / `PostgresStore`) would persist paused HITL threads and preferences across server restarts or multi-worker deployments.
- **Full-page JD ingestion & multi-board coverage:** Adzuna payloads often contain snippet-length descriptions that undercount skills; adding secondary job boards and full-description fetching would improve skill recall and salary coverage.
- **Candidate-supply signals:** Combining posting velocity with labor-supply benchmarks would convert the posting-side outlook into a true time-to-hire estimate.
