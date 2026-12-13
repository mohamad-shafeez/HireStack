# Architecture — HireStack (Talent Market Scout Agent)

HireStack separates **orchestration** (LangGraph), **LLM reasoning** (Google Gemini primary with optional Groq Cloud fallback via LangChain structured outputs and tool binding), **deterministic calculations** (pure Python services), **persistence** (SQLite + LangGraph `InMemoryStore`), **observability** (Glass-Box Execution Trace + clickable evidence provenance), **HTTP transport** (FastAPI), and **presentation** (standalone HTML/CSS/JS).

## 1. End-to-End LangGraph `StateGraph` (Batches 1–6)

```text
START
  -> initialize_run
  -> resolve_preferences              (reads saved user preferences from LangGraph Store)
  -> assess_clarity
       |-- (unclear & round < max)  -> clarify_with_user [interrupt()] -> assess_clarity
       |-- (unclear & round >= max) -> mark_unresolved -> END
       |-- (clear)                  -> generate_search_plan
                                         -> approve_search_plan [interrupt()]
                                              |-- (rejected) -> mark_plan_rejected -> END
                                              |-- (approved/edited) -> mark_search_ready -> prepare_search
                                                   -> search_agent <--> execute_search_tools (ToolNode)
                                                   -> process_search_results
                                                   -> check_coverage
                                                        |-- (expand & attempts < 2) -> broaden_search -> search_agent
                                                        |-- (sufficient / exhausted / failed) -> finalize_search
                                                             |-- (search_failed) -> END
                                                             |-- (search_completed*) -> prepare_analysis
                                                                  |-- (0 postings) -> aggregate_analysis
                                                                  |-- (>0 postings) -> LangGraph Send("analyze_skill_batch") x N
                                                                                        [parallel workers, max_concurrency=4]
                                                                                     -> aggregate_analysis
                                                                                     -> finalize_analysis
                                                                                     -> build_breakdown          (Feature A — pure Python)
                                                                                     -> build_job_description    (Feature B — lead or JD audit)
                                                                                     -> synthesize_brief         (MarketBrief + retry/fallback)
                                                                                     -> render_and_persist_report (validate, JSON/MD, SQLite, Store)
                                                                                     -> END
```

`RunManager` executes the compiled graph using `graph.stream(..., stream_mode="updates")`, capturing real per-node transitions, sanitized before/after state diffs, and `interrupt_requested` / `interrupt_resumed` events for Feature C (Glass-Box Execution Trace).

## 2. Dual LLM Provider Layer (`app/services/llm/factory.py`)

`UnifiedLLMClient` (aliased as `GeminiLLMClient` for backward compatibility) supports:

- **Primary provider:** Google Gemini (`LLM_PROVIDER=google` or `gemini`, via `langchain-google-genai`, `GEMINI_API_KEY`, `LLM_MODEL`).
- **Optional fallback provider:** Groq Cloud (`LLM_FALLBACK_PROVIDER=groq`, via official `langchain-groq`, `GROQ_API_KEY`, `LLM_FALLBACK_MODEL`).
- **Error classification & bounded retries:** `classify_llm_error` distinguishes `rate_limit` (429), `timeout`, `transient_server` (5xx), `auth` (401/403), `malformed_output`, and `capability`. Transient/rate-limit errors retry up to `LLM_PRIMARY_MAX_RETRIES` on the primary provider before falling back; `auth` and `capability` failures skip redundant primary retries and fall back immediately.
- **Capability checks:** Before invoking tool calling (`invoke_search_agent`) or structured output (`with_structured_output`), the client verifies model support and raises a structured `LLMServiceError(error_category="capability")` rather than fabricating tool calls.

## 3. LLM Reasoning vs. Deterministic Python Boundary

| Stage | Owner | Responsibility |
| :--- | :--- | :--- |
| Clarity check & search planning | **LLM (Gemini / Groq fallback)** (structured Pydantic output) | Decide if role/location need clarification; propose search titles & expansion variants. |
| Job search tool calls | **LLM (`bind_tools`)** + **LangGraph `ToolNode`** | Invoke `search_jobs` (`@tool`) against Adzuna Jobs API v1. |
| Normalization, deduplication, relevance | **Deterministic Python** | Parse verified country currency, explicit-only pay periods, and conservative work modes (`None` when unstated), 3-tier dedupe, and filter off-target roles. |
| Skill extraction from snippets | **LLM** (parallel `Send` workers) | Extract only explicitly mentioned skills per posting snippet into `BatchSkillExtractionOutput`. |
| Demand, compensation, skills, confidence, outlook | **Deterministic Python** | Reject hallucinated `posting_id`s, merge aliases, compute counts, non-predicted salary stats, confidence tags, and hiring outlook. |
| Feature A title/work-mode breakdown | **Deterministic Python** (`breakdown.py`) | Group retained postings by title variant and work mode with zero extra Adzuna or LLM calls. |
| Feature B JD extraction / lead | **LLM** (with deterministic Python fallback) | Extract skills/salary from `existing_jd` or write a grounded job-ad lead without inventing company claims. |
| Final `MarketBrief` narrative | **LLM** (primary -> retry -> fallback provider/model -> Python fallback) | Write executive summary and narrative framing; Python validates all narrative numbers (`validate_narrative_numbers`) and overwrites/validates every numeric metric and evidence ID. |
| Validation, JSON & Markdown rendering, Trace recording | **Deterministic Python** | Verify `MarketBrief` against `MarketMetrics`, serialize JSON/Markdown, capture sanitized Glass-Box trace events, and persist to SQLite. |

## 4. Parallel Analysis with LangGraph `Send`

- **`prepare_analysis` (`app/graph/nodes/analysis_node.py`):** Records a UTC `analysis_reference_date` and splits retained postings into chunks of at most `ANALYSIS_BATCH_SIZE` (default `50`).
- **Conditional `Send` Fan-Out (`app/graph/routing.py`):** Routes `0` postings directly to `aggregate_analysis`; otherwise dispatches `[Send("analyze_skill_batch", BatchWorkerState(...)), ...]` with concurrency capped at `ANALYSIS_MAX_CONCURRENCY` (default `4`).
- **`analyze_skill_batch` Worker:** Calls `llm_client.extract_skills_for_batch(...)` with bounded retries, discards any hallucinated `posting_id`, and returns a structured failed result rather than crashing if all retries fail.
- **Parallel-Safe Reducers (`app/graph/state.py`):** `_merge_batch_results` deduplicates concurrent worker outputs by `batch_id` and sorts stably by `(batch_index, batch_id)`; `_merge_unique_strings` deduplicates batch IDs; `operator.add` appends warnings and trace events safely.

## 5. Feature C — Glass-Box Execution Trace & Clickable Evidence Provenance

- **Trace Model (`app/models/trace.py`):** Typed `TraceEvent` with deterministic `event_id` (`build_trace_event_id`), `run_id`, `thread_id`, monotonic `sequence`, `node_name`, `event_type` (`node_completed`, `interrupt_requested`, `interrupt_resumed`, `run_failed`), `timestamp_utc`, `duration_ms`, `summary`, and sanitized `state_diff`.
- **Trace Recorder (`app/services/trace/recorder.py`):** Compares before/after values across `SAFE_DIFF_FIELDS` only and redacts any secret-like strings via `sanitize_trace_value`.
- **Persistence (`app/storage/database.py`):** Persists events idempotently (`INSERT OR IGNORE`) into `run_trace_events` and supports run-scoped batch evidence lookup (`get_run_postings_by_ids`) so one run can never inspect another run's postings.
- **API Endpoints (`app/api/routes/runs.py`):**
  - `GET /api/runs/{run_id}/trace` — returns ordered `TraceEvent` list.
  - `GET /api/runs/{run_id}/evidence?posting_ids=id1,id2` — returns run-scoped supporting postings in requested order.
  - `GET /api/runs/{run_id}/evidence/{posting_id}` — returns a single run-scoped posting.

## 6. Checkpointer vs. Long-Term Store vs. SQLite

HireStack compiles the LangGraph `StateGraph` with **both** `MemorySaver` and `InMemoryStore`:

1. **Checkpointer (`MemorySaver`):** Scoped to a single run (`thread_id == run_id`). Keeps paused HITL state alive between `interrupt()` and `Command(resume=...)`. Process-local (`langgraph==1.3.3` does not bundle `SqliteSaver`).
2. **Long-Term Store (`InMemoryStore`):** Scoped by `clean_user` across separate runs (`namespace=("hirestack", "preferences", clean_user)`, currently resolved via `DEFAULT_USER_ID = "default_user"`). Process-local (`langgraph==1.3.3` does not bundle `SqliteStore`).
3. **SQLite (`data/talent_market_scout.db`):** Durable local disk storage across four tables:
   - `run_postings` — deduplicated and filtered `JobPosting` records indexed by `(run_id, posting_id)`.
   - `run_search_attempts` — search query attempt telemetry and coverage audit records indexed by `(run_id, attempt_number)`.
   - `run_reports` — validated `brief_json`, `markdown_text`, `report_status`, `generation_mechanism` indexed by `run_id`.
   - `run_trace_events` — ordered, sanitized Glass-Box `TraceEvent` records per `run_id`.

## 7. Frontend Architecture (`frontend/`)

The standalone web UI (`index.html`, `css/styles.css`, `js/app.js`) uses HireStack's Warm Editorial Intelligence palette (`#F5F3EB`, `#FFFEFA`, `#315B4B`, `#DCE7DB`, `#BD7959`, `#29352F`, `#777E76`, `#E5E1D7`) with zero inline CSS or JavaScript:

- **Screen 1:** Intake form (`role`, `location`, optional `seniority`, `work_mode`, `currency`, `employment_type`, `additional_requirements`, and collapsible `existing_jd`; store preferences resolve via `DEFAULT_USER_ID`).
- **Screen 2:** Clarification Q&A (HITL pause 1).
- **Screen 3:** Search Plan Review & Editing (HITL pause 2).
- **Screen 4:** Search Progress, Collected Postings Table, and Parallel Analysis Progress.
- **Screen 5 (`#screen-results`):** Full Market Brief Results Dashboard with 11 structured sections, clickable confidence badges (`.evidence-trigger-btn`) and supporting-posting counts (`.evidence-count-btn`) opening the Evidence Drawer, collapsible Glass-Box Execution Trace panel (`#brief-trace-panel`), Feature A breakdown table, Feature B JD Lead / Audit panel, and one-click JSON & Markdown downloads.
