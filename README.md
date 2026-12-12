# HireStack — Talent Market Scout Agent

*Talent market intelligence before the job ad.*

---

## 1. What HireStack Does

HireStack is an AI-assisted talent market research agent built with **LangGraph**, **FastAPI**, **Pydantic v2**, **Adzuna Jobs API v1**, and **Google Gemini** (with optional **Groq Cloud** fallback). Given a hiring request (target role, location, optional seniority, work mode, currency, and an optional existing job description), HireStack clarifies ambiguous inputs, lets the recruiter review and edit the search plan, searches live job postings, extracts skills in parallel, computes deterministic market benchmarks, and delivers a grounded **MarketBrief** in both JSON and Markdown.

Every number in a HireStack report is calculated in deterministic Python from collected postings—never invented by an LLM. Every claim carries a confidence level (`High`, `Medium`, `Low`) and clickable evidence IDs pointing back to the exact job postings stored for that run.

## 2. Intended Users

- **Recruiters & Talent Acquisition Partners** calibrating salary expectations, must-have skills, and hiring difficulty before launching a search.
- **Hiring Managers** deciding whether an existing job description is missing high-demand skills or priced below the current market median.
- **Agency Account Leads** preparing a structured, evidence-backed client briefing before opening a role.

## 3. Full Application Workflow

1. **Intake (Screen 1):** User submits target role, location, optional seniority, work mode, currency, `user_id`, and optional existing JD via `POST /api/runs`.
2. **Preference Recall:** `resolve_preferences` checks LangGraph `InMemoryStore` for saved non-sensitive user preferences (explicit current-run inputs always win).
3. **Clarity Assessment & HITL Pause 1 (Screen 2):** If role or location is ambiguous (e.g., `"Engineer"` in `"Texas"`), the graph pauses with `interrupt()` and returns targeted clarifying questions. The user replies via `POST /api/runs/{run_id}/clarification` to resume the exact same `thread_id`.
4. **Search Plan Approval & HITL Pause 2 (Screen 3):** The agent proposes primary and expanded search titles, location, date window, and target posting count, then pauses with `interrupt()`. The user approves, edits, or rejects via `POST /api/runs/{run_id}/search-plan`.
5. **Tool-Calling Job Search & Coverage Expansion (Screen 4):** The model-bound `search_jobs` LangChain `@tool` fetches Adzuna postings in a LangGraph `ToolNode` loop, normalizes fields, deduplicates conservatively across 3 tiers, filters off-target titles, and broadens up to **2 times** if relevant postings fall below threshold.
6. **Parallel Skill Analysis:** Retained postings are chunked (default batch size `50`, concurrency cap `4`) and fanned out via LangGraph's `Send` API for parallel snippet skill extraction, followed by deterministic Python aggregation (demand, recency, top employers, non-predicted compensation percentiles, skill alias normalization, confidence scoring, and hiring outlook).
7. **Standout Features & Report Synthesis (Screen 5):** HireStack generates Feature A (Title-Variant & Work-Mode Breakdown), Feature B (Client-Ready JD Lead or Existing-JD Market-Gap Audit), and the validated `MarketBrief` (JSON + Markdown), while recording Feature C (Glass-Box Execution Trace) into SQLite.

## 4. Architecture

HireStack cleanly separates orchestration, LLM reasoning, deterministic math, storage, API transport, and UI:

```text
Frontend (HTML/CSS/JS)
   |
   v
FastAPI Routes (/health, /api/runs/*)
   |
   v
RunManager (streams LangGraph updates + records Glass-Box trace)
   |
   v
LangGraph StateGraph (MemorySaver checkpointer + InMemoryStore)
   |-- UnifiedLLMClient (Google Gemini primary + Groq Cloud fallback)
   |-- AdzunaClient (@tool search_jobs via ToolNode)
   |-- Deterministic Analysis & Reporting Services (pure Python)
   v
SQLite (runs, job_postings, run_reports, run_trace_events)
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full node-by-node graph diagram and state schema.

## 5. Technology Stack

| Layer | Technology |
| :--- | :--- |
| Orchestration | LangGraph `StateGraph`, `interrupt()`, `Command(resume=...)`, `Send`, `ToolNode`, `MemorySaver`, `InMemoryStore` |
| LLM Integration | `langchain-google-genai` (Google Gemini primary) + `langchain-groq` (Groq Cloud optional fallback) |
| Backend API | FastAPI + Uvicorn + Pydantic v2 + `pydantic-settings` |
| Jobs Data Source | Adzuna Jobs API v1 via `httpx` |
| Persistence | SQLite (`sqlite3`) for durable runs, postings, reports, and traces |
| Frontend | Standalone HTML5, CSS3 (Warm Editorial Intelligence palette), Vanilla JS (zero inline code) |
| Testing | `pytest`, FastAPI `TestClient`, `httpx.MockTransport` (101 offline tests) |

## 6. LangGraph Design

- **Typed State (`app/graph/state.py`):** `AgentState` and `BatchWorkerState` with parallel-safe reducers (`_merge_batch_results`, `_merge_unique_strings`, `operator.add`).
- **Conditional Routing (`app/graph/routing.py`):** Routes clarity checks (clarify vs. unresolved vs. plan), plan approval (approve/edit vs. reject), tool loop continuation, coverage expansion (max 2 expansions), and `Send` fan-out (skipping workers when 0 postings exist).
- **Streaming Execution (`app/services/runs/manager.py`):** Runs `graph.stream(..., stream_mode="updates")` to capture authentic node execution timestamps and sanitized state diffs for the Glass-Box Execution Trace.
- **Checkpointer & Store:** Uses `MemorySaver` (per-run `thread_id`) and `InMemoryStore` (cross-run `user_id` preferences). Installed `langgraph==1.3.3` only bundles in-memory variants (see [`docs/USER_PREFERENCES.md`](docs/USER_PREFERENCES.md)).

## 7. Human-in-the-Loop (HITL)

HireStack implements **two** real LangGraph `interrupt()` checkpoints, both resumed via `Command(resume=...)` on the exact same `thread_id`:

1. **Clarification Interrupt (`POST /api/runs/{run_id}/clarification`):** Triggered only when role or location is ambiguous; bounded by `MAX_CLARIFICATION_ROUNDS` so vague replies never loop forever.
2. **Search Plan Approval Interrupt (`POST /api/runs/{run_id}/search-plan`):** Always pauses before calling Adzuna so the user can approve, edit search titles/location/date window, or reject the run cleanly.

## 8. Adzuna Integration

`app/services/job_search/adzuna_client.py` integrates Adzuna Jobs API v1:
- Exposed to the LLM as `@tool("search_jobs")` in `app/tools/job_search_tool.py`.
- Supports multi-page fetching, country inference (`in`, `us`, `gb`, etc.), configurable timeouts, and bounded retries on `429` (honoring `Retry-After`), `5xx`, and network timeouts—with zero retries on `401`/`403`/`400`.
- Preserves partial results if a later page fails and never fabricates postings when Adzuna returns 0 results or errors.

## 9. Gemini and Groq Configuration

`app/services/llm/factory.py` (`UnifiedLLMClient`) supports dual LLM providers:

- **Primary (Google Gemini):** Set `LLM_PROVIDER=google` (or `gemini`), `GEMINI_API_KEY`, and `LLM_MODEL` (e.g., `gemini-2.5-flash`).
- **Optional Fallback (Groq Cloud):** Set `LLM_FALLBACK_PROVIDER=groq`, `GROQ_API_KEY` (from [https://console.groq.com/keys](https://console.groq.com/keys)), and `LLM_FALLBACK_MODEL` (e.g., `llama-3.3-70b-versatile`).
- **Fallback Behaviour:** Transient/rate-limit (`429`/`5xx`/timeout) errors retry up to `LLM_PRIMARY_MAX_RETRIES` on Gemini before falling back to Groq. Auth (`401`/`403`) and capability errors skip redundant primary retries and fall back immediately. If both LLM providers fail during report synthesis, HireStack falls back to a deterministic Python report generator so numeric benchmarks are still delivered honestly.
- **Zero Hardcoded Model Names:** `LLM_MODEL` and `LLM_FALLBACK_MODEL` are configured strictly via environment variables.

## 10. Data Analysis

All quantitative analysis runs in deterministic Python (`app/services/analysis/`):
- **Demand (`demand.py`):** Total retained postings, recency buckets (`<=7d`, `8-14d`, `15-30d`, `>30d`, unknown), conservative employer normalization, and top hiring employers.
- **Compensation (`compensation.py`):** Separates explicit employer-disclosed salaries (`salary_is_predicted=False`), predicted salaries (`True`), and unknown provenance (`None`). Computes disclosure %, median, and middle 50% (P25–P75) in a single dominant currency and annualized period—never inventing FX conversion rates or guessing missing periods.
- **Skills (`skills.py`):** Rejects any hallucinated `posting_id`, normalizes aliases (e.g., `Postgres` -> `PostgreSQL`, while keeping `React` != `React Native`), and counts each skill at most once per posting.
- **Confidence & Hiring Outlook (`confidence.py`, `hiring_outlook.py`):** Assigns `High`/`Medium`/`Low` confidence based on per-insight support counts, and classifies `Favourable`/`Competitive`/`Hard to fill` from posting-side demand pressure with an explicit candidate-supply caveat.

## 11. MarketBrief Output

`MarketBrief` (`app/models/market_brief.py`) is validated against deterministic `MarketMetrics` (`app/services/reporting/validation.py`) and persisted in SQLite `run_reports`. Available formats and API routes:

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check (starts cleanly with zero credentials) |
| `POST` | `/api/runs` | Start a new research run |
| `GET` | `/api/runs/{run_id}` | Fetch current run status, plan, progress, and trace summary |
| `POST` | `/api/runs/{run_id}/clarification` | Submit clarification answers (resumes HITL Pause 1) |
| `POST` | `/api/runs/{run_id}/search-plan` | Approve, edit, or reject search plan (resumes HITL Pause 2) |
| `GET` | `/api/runs/{run_id}/brief` | Fetch structured `MarketBrief` JSON |
| `GET` | `/api/runs/{run_id}/brief/markdown` | Fetch rendered Markdown report |
| `GET` | `/api/runs/{run_id}/brief/download?format=json\|markdown` | Download JSON or Markdown file attachment |
| `GET` | `/api/runs/{run_id}/evidence?posting_ids=id1,id2` | Batch lookup of run-scoped supporting postings |
| `GET` | `/api/runs/{run_id}/evidence/{posting_id}` | Single run-scoped posting inspection |
| `GET` | `/api/runs/{run_id}/trace` | Full chronological Glass-Box `TraceEvent` timeline |
| `GET` | `/api/runs/{run_id}/market-breakdown` | Feature A title-variant & work-mode breakdown |
| `GET` | `/api/runs/{run_id}/job-description` | Feature B JD lead or existing-JD market-gap audit |

## 12. Bonus Features (Standout Capabilities)

- **Feature A — Title-Variant & Work-Mode Breakdown:** Pure-Python grouping of retained postings by title variant and work mode (Remote / Hybrid / Onsite / Unspecified) with zero extra Adzuna or LLM calls.
- **Feature B — Client-Ready JD Lead & Market-Gap Audit:** Generates a grounded job-ad lead when no JD is supplied (`generated_lead`), or audits an uploaded `existing_jd` against live market skill frequencies and median compensation (`existing_jd_audit`).
- **Feature C — Glass-Box Execution Trace & Clickable Evidence Provenance:** Streams real LangGraph node updates and interrupt events into SQLite (`run_trace_events`), renders a collapsible execution timeline in Screen 5, and makes every confidence badge and supporting-posting count clickable to inspect the exact backing job postings in an Evidence Drawer.

## 13. Installation

Requires **Python 3.11+**:

```bash
git clone <your-repo-url>
cd talent-market-scout
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 14. Environment Setup

Copy `.env.example` to `.env` and fill in your own API keys (never commit `.env`):

```bash
cp .env.example .env
```

Key environment variables:
- `LLM_PROVIDER=google` (or `groq`)
- `GEMINI_API_KEY=<your-gemini-key>`
- `LLM_MODEL=<your-gemini-model-id>` (e.g., `gemini-2.5-flash`)
- `LLM_FALLBACK_PROVIDER=groq` *(optional)*
- `GROQ_API_KEY=<your-groq-key>` *(optional)*
- `LLM_FALLBACK_MODEL=<your-groq-model-id>` *(optional, e.g., `llama-3.3-70b-versatile`)*
- `ADZUNA_APP_ID=<your-adzuna-app-id>`
- `ADZUNA_APP_KEY=<your-adzuna-app-key>`

## 15. Running Locally

```bash
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000` in your browser. Health check: `http://localhost:8000/health`.

## 16. Running Tests

```bash
python3 -m pytest -v
```

All **101 automated tests** run completely offline with zero external API calls. See [`docs/TESTING.md`](docs/TESTING.md) for the full test breakdown.

## 17. Deployment

Deployment artifacts (`Dockerfile`, `render.yaml`, and [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)) are included for single-worker container hosting (e.g., Render Web Service) so in-memory `MemorySaver` checkpoints remain reachable across pause/resume requests.

*Honest status:* Live public deployment is currently **BLOCKED** in this offline build environment because no hosting credentials or live API keys are configured here. Follow [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) to deploy with your own Render account and API keys.

## 18. Known Limitations

- **Process-local checkpoints & Store:** Installed `langgraph==1.3.3` only bundles `MemorySaver` and `InMemoryStore`. Paused HITL threads and saved cross-run preferences reset if the server restarts, and multi-worker deployments require sticky routing or a durable checkpointer/store upgrade (e.g., `langgraph-checkpoint-sqlite` / Postgres). Completed reports, postings, and traces are stored durably in local SQLite.
- **Posting-side hiring outlook:** Adzuna provides job postings (demand side), not applicant volumes (supply side); hiring outlook reflects posting-side demand pressure and explicitly notes this caveat.
- **No currency FX conversion:** Mixed-currency postings are excluded from single-currency compensation percentiles rather than converted with stale or invented exchange rates.
- **Offline verification scope:** All 101 automated tests run offline against stubs/mocks. Live Gemini, Groq, Adzuna calls, and manual browser visual click-throughs require local credentials and a running server.

## 19. Sample Runs

See [`samples/README.md`](samples/README.md) and [`scripts/generate_samples.py`](scripts/generate_samples.py).

*Honest status:* Because live `GEMINI_API_KEY`, `GROQ_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` are not present in this offline environment, no fabricated sample JSON/Markdown files were generated. Once you configure `.env` locally, run:

```bash
python3 scripts/generate_samples.py
```

This generates both required real sample runs (clear request: Data Analyst in Bangalore; ambiguous request with clarification pause: Engineer in Texas) into `samples/`.

## 20. Project Structure

```text
talent-market-scout/
├── app/
│   ├── api/routes/         # FastAPI endpoints (health.py, runs.py)
│   ├── core/               # Settings, exceptions, secret-redacting logging
│   ├── graph/              # StateGraph builder, state schema, routing, nodes/
│   ├── models/             # Pydantic v2 domain models (requests, postings, brief, trace)
│   ├── services/           # LLM factory, Adzuna client, analysis, reporting, memory, trace, runs
│   ├── storage/            # SQLite persistence (runs, job_postings, run_reports, run_trace_events)
│   ├── tools/              # LangChain @tool wrapper for Adzuna search_jobs
│   └── main.py             # FastAPI app factory & static UI mount
├── docs/                   # ARCHITECTURE, TECHNICAL_WRITEUP, DEMO_WALKTHROUGH, DEPLOYMENT, FINAL_AUDIT, TESTING, USER_PREFERENCES, IMPLEMENTATION_TRACKER
├── frontend/               # Standalone HTML, CSS, and JS (Screens 1–5 + Trace + Evidence Drawer)
├── samples/                # Sample runs README & target output folder
├── scripts/                # Live sample generator (generate_samples.py)
├── tests/                  # 101 offline unit & integration tests + deterministic fixtures
├── .env.example            # Safe credential template (no real keys)
├── .gitignore              # Excludes .env, .venv, __pycache__, *.pyc, *.db, .pytest_cache, *.pdf
├── Dockerfile              # Single-worker container build
├── render.yaml             # Render Web Service blueprint
├── requirements.txt        # Pinned core dependencies including langchain-groq
└── README.md               # This file
```
