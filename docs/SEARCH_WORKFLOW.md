# Job Search Workflow

This guide explains what happens in HireStack after a user approves (or edits and approves) a `SearchPlan`.

---

## 1. Preparing the Initial Search Pass

When the human approves the `SearchPlan`, the graph transitions from `mark_search_ready` to `prepare_search`:

- Planned queries are built from `search_plan.primary_title` plus `search_plan.alternative_titles`.
- The effective minimum threshold is calculated as `min(search_plan.target_postings, settings.min_relevant_postings)`.
- `expansion_attempt_count` starts at `0` (the initial search pass never counts as an expansion).

---

## 2. Model-Directed Tool Calling

HireStack does not hardcode a direct HTTP fetch loop inside a route or plain function. Instead, it uses a LangChain `@tool` (`search_jobs` in `app/tools/job_search_tool.py`) bound to the LLM:

1. `search_agent_node` sends the approved location, date range, planned queries for the current pass, and the list of `already_executed_queries` to the LLM (`bind_tools([search_jobs])`).
2. The LLM returns an `AIMessage` containing structured `tool_calls` for the queries it chooses to run.
3. Before executing, `search_agent_node` strips any duplicate tool call targeting a query that has already been executed.
4. Conditional routing (`route_after_search_agent`) sends messages with `tool_calls` to `execute_search_tools` (which wraps LangGraph's `ToolNode`).
5. `ToolNode` invokes `search_jobs`, receives JSON results, and returns `ToolMessage` objects to `search_agent_node`.
6. Once the model sees the `ToolMessage` results and emits an `AIMessage` without further tool calls (or reaches `MAX_SEARCH_TOOL_ROUNDS` / `MAX_SEARCH_TOOL_CALLS`), routing advances to `process_search_results`.

---

## 3. Pagination vs. Search Attempts vs. Expansions

These three concepts are tracked independently and never confused:

- **Pagination (`pages_fetched`)**: Inside a single `search_jobs` call, `AdzunaClient` can fetch page 1, page 2, and page 3 (up to `ADZUNA_MAX_PAGES_PER_QUERY`). Fetching multiple pages does **not** increment `expansion_attempt_count`.
- **HTTP Retries (`http_retries_used`)**: If Adzuna returns a transient `429`, `5xx`, or timeout, `AdzunaClient` retries up to `ADZUNA_MAX_HTTP_RETRIES`. Retries do **not** increment `expansion_attempt_count`.
- **Search Expansion (`expansion_attempt_count`)**: Only incremented when `check_coverage` determines there are too few unique relevant postings after a full search pass and routes to `broaden_search`. Strictly capped at **2**.

Every individual tool execution is logged in `AgentState.search_attempts` (and persisted in SQLite `run_search_attempts`) with its query, location, `expansion_round`, `pages_fetched`, `results_fetched`, `http_retries_used`, and status.

---

## 4. Deduplication (`app/services/job_search/deduplication.py`)

Multiple title variants (for example, `Data Analyst` and `Business Data Analyst`) often return overlapping job ads. HireStack merges duplicates conservatively in three tiers:

1. **Source Job ID**: Exact match on `(source, source_job_id)`.
2. **Canonical URL**: Exact match after lowercasing scheme/host and removing fragments and tracking query parameters (`utm_*`, `gclid`, `fbclid`, `ref`, etc.).
3. **Title + Company + Location Fingerprint**: Lowercased, whitespace/punctuation-normalized `(title, company, location)` — applied **only when `company` is non-empty** so two anonymous postings from different employers are never merged by mistake.

Deduplication is idempotent: running it again over already deduplicated postings leaves every valid record unchanged.

---

## 5. Relevance Filtering (`app/services/job_search/relevance.py`)

Deterministic rules evaluate each unique posting against the approved `SearchPlan`:

- **Role Relevance**: Checks token/phrase overlap between the posting's title (or description) and the plan's primary title, alternative titles, and keywords. Obviously unrelated jobs (for example, `Delivery Truck Driver` in a `Data Analyst` search) are rejected with reason `unrelated_role`.
- **Date Range**: If `posted_at` is present and older than `search_plan.date_range_days`, the posting is rejected with reason `outside_date_range`. Missing `posted_at` is not penalized.
- **Work Mode**: Only rejected (`work_mode_mismatch`) when **both** the `SearchPlan` and the posting explicitly declare conflicting modes (for example, plan requires `Remote` and posting explicitly states `Onsite`). Missing `work_mode` never causes rejection.

Rejection counts by reason are tracked in `relevance_rejection_reasons`.

---

## 6. Bounded Search Expansion (Maximum 2)

After `process_search_results`, `check_coverage` routes via a LangGraph conditional edge:

- **Sufficient (`total_unique_postings >= minimum_posting_threshold`)**: Routes to `finalize_search` -> status `search_completed`.
- **Insufficient and `expansion_attempt_count < 2`**: Routes to `broaden_search`, which increments `expansion_attempt_count`, calls `propose_search_expansion` (Pydantic `SearchExpansionPlan`) to propose 1–3 new non-duplicate queries while keeping the approved location and constraints, and loops back to `search_agent`.
- **No fresh queries or `expansion_attempt_count >= 2`**: Stops expanding (a 3rd expansion is structurally impossible) and routes to `finalize_search` -> status `search_completed_with_limitations`, disclosing the exact posting count and expansion count.
- **All API calls failed with 0 postings**: Routes to `finalize_search` -> status `search_failed` with zero fabricated postings.
