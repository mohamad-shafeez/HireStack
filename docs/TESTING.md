# Testing Guide — HireStack

All automated tests run **100% offline** with zero paid Gemini, Groq, or Adzuna API calls. Tests use deterministic stub LLM responses (`tests/fixtures/stub_llm.py`), fake chat models (`tests/unit/test_batch6_llm_providers.py`), mock HTTP transports (`httpx.MockTransport`), and synthetic job postings (`tests/fixtures/fake_jobs_client.py`).

## Running the Test Suite

From the repository root (`talent-market-scout/`):

```bash
python3 -m pytest -v
```

Run Batch 6 tests directly:

```bash
python3 -m pytest -v tests/unit/test_batch6_llm_providers.py tests/unit/test_batch6_trace_and_security.py tests/integration/test_batch6_e2e_and_ui.py
```

## Test Inventory Across All 6 Batches (101 Total Tests)

- **Batches 1–5 baseline:** `89` tests across 17 test files.
- **Batch 6 additions:** `12` new test functions across 3 new test files covering dual LLM providers (Gemini + Groq), Glass-Box Execution Trace, run-scoped batch evidence provenance, E2E clear/ambiguous workflows, credential-free startup, and repository security audit (`89 + 12 = 101`).

### Complete File-by-File Breakdown

| Test File | Count | Scope |
| :--- | :---: | :--- |
| `tests/unit/test_config.py` | 3 | Batch 1 settings loading, bounds validation, secret masking |
| `tests/unit/test_database.py` | 2 | Batch 1 SQLite directory init & connection lifecycle |
| `tests/unit/test_exceptions_and_logging.py` | 2 | Batch 1 structured error metadata & secret redaction filter |
| `tests/unit/test_models.py` | 5 | Batch 1 Pydantic v2 domain models & enum validation |
| `tests/unit/test_graph.py` | 5 | Batch 1 graph compilation, `MemorySaver`, thread config, state isolation |
| `tests/integration/test_health_api.py` | 2 | Batch 1 `/health` endpoint & safe JSON error handlers |
| `tests/unit/test_batch2_workflow.py` | 6 | Batch 2 HITL clarification & search-plan approval/edit/reject + regression |
| `tests/integration/test_runs_api.py` | 4 | Batch 2–6 `/api/runs` lifecycle, 409/422/404/503 handling, status progression |
| `tests/unit/test_adzuna_client.py` | 9 | Batch 3 Adzuna URL construction, pagination, 401/400/429/5xx/timeout retries (`MockTransport`) |
| `tests/unit/test_search_processing.py` | 4 | Batch 3 normalization, 3-tier dedupe, relevance filtering, SQLite idempotency |
| `tests/unit/test_batch3_search_graph.py` | 8 | Batch 3 `@tool` registration, `ToolNode` loop, max-2 expansion cap, zero-result & API-failure honesty |
| `tests/unit/test_analysis_metrics.py` | 11 | Batch 4 demand, non-predicted compensation, skill normalization/counting, confidence & outlook |
| `tests/unit/test_batch4_parallel_graph.py` | 7 | Batch 4 batching, LangGraph `Send` dispatch, 205/500 postings, parallel reducer, failed batches, hallucinated ID rejection |
| `tests/integration/test_frontend.py` | 6 | Batch 2–4 HireStack branding, palette, zero inline code, Screen 4 postings table & analysis progress |
| `tests/unit/test_batch5_reporting.py` | 7 | Batch 5 `MarketBrief` schema, JSON/Markdown rendering, validation anti-tampering, retry/fallback chain, SQLite report persistence |
| `tests/unit/test_batch5_memory_and_features.py` | 5 | Batch 5 LangGraph `InMemoryStore` cross-run preferences, privacy rules, Feature A breakdown (0 extra calls), Feature B JD lead & audit |
| `tests/integration/test_batch5_api_and_dashboard.py` | 3 | Batch 5 API endpoints, SQLite `run_reports` reload, Screen 5 Results Dashboard HTML/CSS/JS verification |
| `tests/unit/test_batch6_llm_providers.py` | 6 | Batch 6 Gemini primary + Groq fallback normalization, missing credentials, 429 retry + fallback, 401 immediate fallback, tool-calling capability check, zero API-key leakage |
| `tests/unit/test_batch6_trace_and_security.py` | 3 | Batch 6 real trace capture, UTC timestamps, state-diff secret sanitization, SQLite `run_trace_events` idempotency, `.gitignore` / `.env.example` / repo secret scan |
| `tests/integration/test_batch6_e2e_and_ui.py` | 3 | Batch 6 clear & ambiguous E2E runs with trace capture, run-scoped batch `/evidence?posting_ids=...` isolation, credential-free startup, Trace UI & clickable evidence controls |
| **Total** | **101** | **All offline; zero live API calls** |

## What Is Not Verified by Offline Tests

- **Live Google Gemini API calls** (requires real `GEMINI_API_KEY` and `LLM_MODEL` in `.env`).
- **Live Groq Cloud API calls** (requires real `GROQ_API_KEY` and `LLM_FALLBACK_MODEL` in `.env`).
- **Live Adzuna Jobs API v1 calls** (requires real `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` in `.env`).
- **Manual browser visual click-through** (frontend tests verify served HTML, CSS, and JS via FastAPI `TestClient`, not in a live browser engine).
