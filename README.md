<div align="center">

# 🧭 HireStack

### Talent Market Scout Agent

**Know the job market _before_ you write the job ad.**

Give it a role and a location. It asks you what it needs, searches real job postings,
and hands back an evidence-backed market brief: how many jobs are open, what they pay,
which skills employers want, and how hard the role will be to hire.

<br/>

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C)
![LangChain](https://img.shields.io/badge/LangChain-Tool%20Calling-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![Gemini](https://img.shields.io/badge/LLM-Gemini%20%2B%20Groq%20fallback-4285F4?logo=googlegemini&logoColor=white)
![Adzuna](https://img.shields.io/badge/Jobs%20Data-Adzuna%20API-F26B21)
![Tests](https://img.shields.io/badge/tests-116%20passing-2EA44F)

<!-- After deploying, add your live link here, e.g.: **[🌐 Live demo](https://your-app.onrender.com)** -->
<!-- Add a screenshot of the Market Brief dashboard here: ![HireStack dashboard](docs/screenshot.png) -->

</div>

---

## 📑 Table of contents

- [What is HireStack? (plain English)](#-what-is-hirestack-plain-english)
- [Key features](#-key-features)
- [How it works](#-how-it-works)
- [The LangGraph agent](#-the-langgraph-agent)
- [Human-in-the-loop](#-human-in-the-loop-the-agent-asks-you)
- [Where the numbers come from](#-where-the-numbers-come-from-no-ai-guesswork)
- [What's in a market brief](#-whats-in-a-market-brief)
- [Reliability and edge cases](#-reliability-and-edge-cases)
- [Quick start](#-quick-start)
- [Configuration](#-configuration)
- [API reference](#-api-reference)
- [Testing](#-testing)
- [Sample runs](#-sample-runs)
- [Deployment](#-deployment)
- [Project structure](#-project-structure)
- [Assessment checklist](#-assessment-checklist)
- [Known limitations (honest list)](#-known-limitations-honest-list)
- [Documentation](#-documentation)

---

## 💡 What is HireStack? (plain English)

Before a company publishes a job ad, someone usually has to answer three questions:

1. **How competitive is this role in this city?**
2. **What should we pay?**
3. **Which skills should the job description lead with?**

Doing that by hand takes hours, and the answers rarely come with proof.

**HireStack does it in minutes, with proof.** You type something like _"Data Analyst, Bangalore"_.
HireStack:

1. checks if your request is clear, and **asks you questions** if it is not (for example, "Engineer" could mean software, civil or mechanical),
2. **shows you its search plan** and lets you approve or edit it,
3. **fetches real job postings** from the Adzuna jobs API,
4. removes duplicates and unrelated jobs,
5. reads the postings to find the **skills** employers ask for,
6. calculates **demand, salary and skill statistics**,
7. writes a **market brief** you can hand to a client, as JSON and as Markdown.

Every number in the brief links back to the exact job postings behind it, so anyone can click and verify.

<details>
<summary><b>📖 Mini glossary for non-technical readers</b></summary>

| Term | Meaning |
| :--- | :--- |
| **Agent** | A program that decides its own next step instead of following one fixed script. |
| **LangGraph** | A library that lets us draw the agent's steps as a map (a "graph") with decision points. |
| **Human-in-the-loop** | The agent pauses and waits for a person's answer before continuing. |
| **Tool calling** | The AI model chooses to run a tool (here: the job search) and reads the result. |
| **Checkpointer** | A save point. It lets a paused run continue exactly where it stopped. |
| **Pydantic** | A library that checks data has the right shape, so the report cannot contain garbage. |
| **Adzuna** | A public jobs API. It is our source of real job postings. |
| **Confidence tag** | A High / Medium / Low label showing how much evidence backs a finding. |

</details>

---

## ✨ Key features

### Core (everything the assessment asked for)

| | Feature | What it means |
| :-: | :--- | :--- |
| 🗺️ | **Explicit LangGraph `StateGraph`** | A typed state, named nodes and routing decisions made inside the graph. |
| ⏸️ | **Two human-in-the-loop pauses** | Clarifying questions, then search-plan approval. Both use `interrupt()` and resume with `Command(resume=...)`. |
| 💾 | **Checkpointer** | `MemorySaver` keyed by `thread_id`, so a paused run resumes on the same thread. |
| 🔧 | **Real tool calling** | `search_jobs` is a LangChain `@tool` bound to the model. The model decides when and how to call it. |
| 🔁 | **Search broadening (max 2 retries)** | Too few postings? It widens the search, at most twice, then continues and says so in the brief. |
| ⚡ | **Parallel batch analysis** | Large result sets are split into batches and analysed in parallel with LangGraph's `Send` API. |
| 📊 | **Demand, pay and skills analysis** | Volume, recency, top employers, salary median and middle 50%, and skill counts. |
| 🏷️ | **Confidence tags and hiring outlook** | Every insight is tagged. Each brief has exactly one of Favourable, Competitive or Hard to fill. |
| 🧾 | **Structured output** | The brief is a validated Pydantic model, never parsed from free text. |
| 🛡️ | **Fallbacks** | Gemini, then retry, then Groq, then a pure-Python brief. A run never crashes. |
| 🧠 | **Long-term memory** | A LangGraph Store remembers preferences such as reporting currency across runs. |
| 🖥️ | **Web UI** | A five-screen dashboard that handles both pauses, with JSON and Markdown downloads. |

### Standout extras

| | Feature | What it does |
| :-: | :--- | :--- |
| 🔬 | **Glass-Box execution trace** | Every node run, pause and resume is logged to SQLite and shown as a numbered timeline in the UI. |
| 🔗 | **Clickable evidence drawer** | Click any count (for example "9 postings") to see the exact job ads behind it. |
| 🧮 | **Deterministic math lock** | Python computes every number. A validator rejects AI-written text that contains numbers we did not calculate. |
| 📈 | **Title-variant and work-mode breakdown** | Compares title variants (Data Analyst vs Business Analyst) and Remote, Hybrid and On-site roles: counts and pay per slice. |
| 📝 | **Job description support** | Paste an existing JD to get a market-gap audit (missing in-demand skills, title and pay gaps). With no JD, it drafts a ready-to-edit job-ad lead from the data. |

---

## 🔄 How it works

```mermaid
flowchart LR
    A["👤 Hiring request<br/>role + location"] --> B["❓ Clarify<br/>if unclear"]
    B --> C["📋 Search plan<br/>you approve or edit"]
    C --> D["🔎 Fetch real jobs<br/>Adzuna via tool calling"]
    D --> E["🧹 Dedupe + filter<br/>broaden if too few"]
    E --> F["⚡ Parallel analysis<br/>skills, pay, demand"]
    F --> G["📄 Market brief<br/>JSON + Markdown"]
    G --> H["🔍 Evidence<br/>click to verify"]
```

**Architecture at a glance**

```text
Frontend (HTML / CSS / JS)
        │
        ▼
FastAPI routes (/health, /api/runs/*)
        │
        ▼
RunManager ── streams LangGraph updates and records the Glass-Box trace
        │
        ▼
LangGraph StateGraph (MemorySaver checkpointer + InMemoryStore)
        ├── UnifiedLLMClient   Gemini (primary) + Groq (fallback)
        ├── AdzunaClient       exposed as @tool search_jobs via ToolNode
        └── Analysis + Reporting services (pure Python)
        │
        ▼
SQLite  runs · postings · search attempts · reports · trace events
```

**Design rule:** the AI does the _language_ work (understanding requests, reading job text,
writing a short summary). Plain Python does all the _math_.

---

## 🗺️ The LangGraph agent

Every box below is a real node in `app/graph/builder.py`. Diamonds are routing decisions made by conditional edges.

```mermaid
flowchart TD
    S(["▶ START"]) --> I["initialize_run"]
    I --> P["resolve_preferences<br/>(LangGraph Store)"]
    P --> CL{"assess_clarity<br/>request clear?"}

    CL -- "unclear" --> Q["clarify_with_user<br/>⏸ interrupt() #1"]
    Q -- "Command(resume=answers)" --> CL
    CL -- "still vague after max rounds" --> U(["⛔ ask for a more specific request"])

    CL -- "clear" --> SP["generate_search_plan"]
    SP --> AP["approve_search_plan<br/>⏸ interrupt() #2"]
    AP -- "rejected" --> RJ(["⛔ run cancelled"])
    AP -- "approved or edited" --> PS["prepare_search"]

    PS --> SA["search_agent<br/>LLM with bound search_jobs tool"]
    SA -- "model requests a tool call" --> ET["execute_search_tools<br/>(ToolNode)"]
    ET --> SA
    SA -- "done searching" --> PR["process_search_results<br/>normalize + dedupe + relevance filter"]
    PR --> CC{"check_coverage<br/>enough postings?"}
    CC -- "too few and retries left (max 2)" --> BR["broaden_search"]
    BR --> SA
    CC -- "enough, or retries used up" --> FS["finalize_search"]
    FS -- "search failed" --> F1(["⛔ end with honest failure"])
    FS --> PA["prepare_analysis"]

    PA -- "Send: one worker per batch" --> W["analyze_skill_batch<br/>(runs in parallel)"]
    W --> AG["aggregate_analysis"]
    PA -- "no postings" --> AG
    AG --> FA["finalize_analysis<br/>metrics, confidence, outlook"]
    FA --> BD["build_breakdown"]
    BD --> JD["build_job_description"]
    JD --> SY["synthesize_brief"]
    SY --> RP["render_and_persist_report<br/>JSON + Markdown + SQLite"]
    RP --> E(["🏁 END"])
```

### State (`AgentState`, `app/graph/state.py`)

The state is a typed dictionary that every node reads from and writes to. Grouped by purpose:

| Group | Example fields | Purpose |
| :--- | :--- | :--- |
| **Intake** | `run_id`, `original_request`, `normalized_request`, `effective_currency` | The request as submitted and as validated. |
| **Clarification** | `clarification_questions`, `clarification_answers`, `clarification_round`, `is_request_clear` | Drives the first pause and the loop limit. |
| **Search plan** | `search_plan`, `search_plan_status` | The plan the user approves, edits or rejects. |
| **Search** | `search_messages`, `search_attempts`, `expansion_attempt_count`, `postings`, `duplicate_count`, `irrelevant_count`, `coverage_decision` | Tool-calling loop, coverage checks and the 2-retry cap. |
| **Analysis** | `analysis_batches`, `batch_results`, `failed_batch_ids`, `skill_extraction_coverage` | Parallel batch results, merged safely. |
| **Metrics** | `demand_metrics`, `compensation_metrics`, `skill_frequencies`, `insight_candidates`, `hiring_outlook` | Numbers computed in Python. |
| **Output** | `market_brief`, `report_status`, `generation_mechanism` | The validated brief and how it was produced. |
| **Diagnostics** | `search_limitations`, `analysis_warnings`, `api_error_details` | Honest notes carried into the brief. |

Parallel workers write to `batch_results` through a **reducer** (`_merge_batch_results`), so they never overwrite or duplicate each other. A separate `BatchWorkerState` is passed to each `Send` worker.

---

## ⏸️ Human-in-the-loop: the agent asks you

HireStack pauses **twice**, using LangGraph's real `interrupt()`. Each pause resumes with `Command(resume=...)` on the **same `thread_id`**, backed by the `MemorySaver` checkpointer.

| Pause | When | What you can do | Endpoint |
| :-: | :--- | :--- | :--- |
| **#1 Clarification** | Only if the role or location is ambiguous | Answer 1 to 3 targeted questions. | `POST /api/runs/{run_id}/clarification` |
| **#2 Plan approval** | Always, before any job search | Approve, edit titles, location or date window, or reject. | `POST /api/runs/{run_id}/search-plan` |

**Examples**

- `"Data Analyst, Bangalore"` is clear, so pause #1 is **skipped** and you go straight to the plan.
- `"Engineer, Texas"` is ambiguous, so the agent asks which kind of engineer and which part of Texas, then **resumes from the exact same point** with your answers.

**Vague answers never trap you.** Clarification is capped by `MAX_CLARIFICATION_ROUNDS` (default 2). After that, the run stops gracefully and asks for a more specific request.

---

## 🧮 Where the numbers come from (no AI guesswork)

| Dimension | How it is calculated |
| :--- | :--- |
| **Demand and volume** | Relevant postings, recency buckets (≤7 days, 8–14, 15–30, older, unknown), unique employers, top hiring employers and employer concentration. |
| **Compensation** | Share of postings that disclose pay, then median and middle 50% (P25 to P75) in **one currency and one period**. Employer-stated salaries are kept separate from Adzuna-**predicted** ones (predicted ones are excluded). Pay periods are never guessed. Monthly and hourly figures are converted with the stated assumptions, which are printed in the brief. Mixed currencies are excluded, not silently blended. |
| **Skills** | The AI reads each posting and lists skills. Python then merges spelling variants (for example `Postgres` and `PostgreSQL`) and counts each skill **once per posting**, with a known denominator such as `65/100 postings`. Hallucinated posting IDs are discarded. |

### Confidence tags (High / Medium / Low)

Thresholds are set in one place (`.env` / config), not buried in prompts.

| Tag | Rule (defaults) | Meaning |
| :-: | :--- | :--- |
| 🟢 **High** | ≥ 30 supporting postings and ≥ 80% data coverage | Strong evidence. Safe to share. |
| 🟡 **Medium** | 10 to 29 supporting postings | Share with a caveat. |
| 🔴 **Low** | < 10 supporting postings or poor coverage | Directional only. |

### Hiring outlook (exactly one per brief)

A transparent score from posting-side evidence:

| Signal | Points |
| :--- | :-: |
| 40+ relevant postings (or 15+) | +2 (or +1) |
| 15+ unique employers (or 6+) | +2 (or +1) |
| 5+ skills appearing in 40%+ of postings | +1 |

**Score ≥ 4 → Hard to fill · 2 to 3 → Competitive · 0 to 1 → Favourable.**

> ⚠️ Job ads show **employer demand**, not how many candidates exist. The outlook is a _directional estimate based on postings_, and every brief says so.

---

## 📄 What's in a market brief

Delivered as validated **JSON** and readable **Markdown** (one-click download in the UI).

1. **Summary**: 2 to 3 sentences on the market for this role and place.
2. **Demand and volume**: postings, recency, employers.
3. **Compensation**: disclosure rate, median and middle 50% (when enough comparable data exists).
4. **Skills**: top skills with `count/total` and a confidence tag.
5. **Insights**: each with a confidence tag, the number of postings behind it and clickable evidence IDs.
6. **Recommendations**: suggested job title, salary band (only when there are at least 3 comparable salaries) and top skills to lead the job ad with.
7. **Hiring outlook**: one of the three levels, with a one-line reason.
8. **Title-variant and work-mode breakdown**.
9. **Job description support**: market-gap audit or a ready-to-edit job-ad lead.
10. **Run notes**: questions asked, answers given, postings analysed, assumptions and limitations.
11. **Evidence references**: every supporting posting with its original Adzuna link.

---

## 🛡️ Reliability and edge cases

| Situation | What HireStack does |
| :--- | :--- |
| **More than 200 postings** | Splits them into batches (default 50), analyses in parallel with a concurrency cap, then merges. |
| **Few results (niche role, small town)** | Broadens the search up to 2 times, then continues with what it has and **says so in the brief**. |
| **Vague request or vague answer** | Asks targeted questions. Stops cleanly after the round limit. |
| **Missing or messy salaries** | No salary, predicted salary, unknown period or mixed currency are each handled and **disclosed**. Nothing is invented. |
| **Adzuna rate limits, timeouts, errors** | Retries `429` (respecting `Retry-After`), `5xx` and timeouts with a bound. Never retries `400`, `401` or `403`. Keeps partial pages. **Never fabricates postings.** |
| **LLM fails or returns bad output** | Gemini → bounded retry → Groq fallback → pure-Python deterministic brief. |
| **AI writes a number we did not compute** | `validate_narrative_numbers()` rejects it and triggers a retry or a Python-written sentence. |
| **A skill-analysis batch fails** | That batch is recorded as failed. The rest of the run continues and the brief reports the lower coverage. |
| **Secrets** | Held as `SecretStr`, scrubbed from logs, never written to SQLite, the Store or traces. |

---

## 🚀 Quick start

**You need:** Python 3.11+, a free [Adzuna API key](https://developer.adzuna.com/), and a [Gemini API key](https://aistudio.google.com/). A [Groq key](https://console.groq.com/keys) is optional (fallback).

```bash
# 1. Clone
git clone https://github.com/mohamad-shafeez/HireStack.git
cd HireStack

# 2. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your keys
cp .env.example .env               # Windows: copy .env.example .env
#    then open .env and fill in the values (see Configuration)

# 5. Run
uvicorn app.main:app --reload --port 8000   # Windows: python -m uvicorn app.main:app --reload --port 8000
```

Open **http://localhost:8000** and start a research run. Health check: **http://localhost:8000/health**.

> The app starts even with no keys (the health check works), but real research runs need the Gemini and Adzuna credentials.

---

## ⚙️ Configuration

Copy `.env.example` to `.env`. **Never commit `.env`.**

### Required for live runs

| Variable | Description |
| :--- | :--- |
| `GEMINI_API_KEY` | Google Gemini API key (primary LLM). |
| `LLM_MODEL` | Gemini model ID. There is no hardcoded model name, so you must set it. |
| `ADZUNA_APP_ID` | Adzuna application ID. |
| `ADZUNA_APP_KEY` | Adzuna application key. |

### Optional fallback LLM

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `google` | Primary provider (`google` / `gemini` / `groq`). |
| `LLM_FALLBACK_PROVIDER` | `groq` | Fallback provider. |
| `GROQ_API_KEY` | | Groq API key. |
| `LLM_FALLBACK_MODEL` | | Groq model ID. |
| `LLM_TIMEOUT_SECONDS` | `45.0` | Per-call timeout. |
| `LLM_PRIMARY_MAX_RETRIES` | `1` | Retries on the primary before falling back. |
| `BRIEF_GENERATION_MAX_RETRIES` | `2` | Retries for malformed brief output. |

### Search behaviour

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ADZUNA_COUNTRY` | `in` | Country endpoint (`in`, `us`, `gb`, …). |
| `ADZUNA_RESULTS_PER_PAGE` | `50` | Results per page. |
| `ADZUNA_MAX_PAGES_PER_QUERY` | `3` | Pagination depth. |
| `ADZUNA_TIMEOUT_SECONDS` | `15.0` | HTTP timeout. |
| `ADZUNA_MAX_HTTP_RETRIES` | `2` | Network retries (these do not count as search expansions). |
| `TARGET_POSTINGS` | `100` | Postings the plan aims for. |
| `MIN_RELEVANT_POSTINGS` | `25` | Below this, the agent broadens the search. |
| `SEARCH_DATE_RANGE_DAYS` | `30` | Default look-back window. |
| `MAX_SEARCH_EXPANSIONS` | `2` | Maximum broaden-and-retry rounds. |
| `MAX_CLARIFICATION_ROUNDS` | `2` | Maximum clarification rounds. |
| `MAX_SEARCH_TOOL_ROUNDS` / `MAX_SEARCH_TOOL_CALLS` | `4` / `8` | Caps on the model's tool loop. |

### Analysis and confidence

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ANALYSIS_BATCH_SIZE` | `50` | Postings per parallel batch. |
| `ANALYSIS_MAX_CONCURRENCY` | `4` | Parallel workers at once. |
| `ANALYSIS_BATCH_MAX_RETRIES` | `1` | Retries for a failed batch. |
| `HOURS_PER_WORK_WEEK` / `WORK_WEEKS_PER_YEAR` | `40` / `52` | Assumptions for converting pay to annual. |
| `CONFIDENCE_HIGH_MIN_POSTINGS` | `30` | Minimum postings for High. |
| `CONFIDENCE_MEDIUM_MIN_POSTINGS` | `10` | Minimum postings for Medium. |
| `CONFIDENCE_MIN_COVERAGE_PCT` | `80.0` | Minimum data coverage for High. |

### App

`APP_NAME`, `APP_ENV`, `LOG_LEVEL`, `CORS_ORIGINS`, `DATABASE_PATH` (default `data/talent_market_scout.db`).

---

## 🔌 API reference

| Method | Endpoint | Purpose |
| :-: | :--- | :--- |
| `GET` | `/health` | Health check (starts with zero credentials). |
| `POST` | `/api/runs` | Start a research run. |
| `GET` | `/api/runs/{run_id}` | Status, plan, progress and trace summary. |
| `POST` | `/api/runs/{run_id}/clarification` | Answer questions and **resume pause #1**. |
| `POST` | `/api/runs/{run_id}/search-plan` | Approve, edit or reject and **resume pause #2**. |
| `GET` | `/api/runs/{run_id}/brief` | Market brief as JSON. |
| `GET` | `/api/runs/{run_id}/brief/markdown` | Market brief as Markdown. |
| `GET` | `/api/runs/{run_id}/brief/download?format=json\|markdown` | Download as a file. |
| `GET` | `/api/runs/{run_id}/evidence?posting_ids=id1,id2` | Look up supporting postings (batch). |
| `GET` | `/api/runs/{run_id}/evidence/{posting_id}` | Inspect a single posting. |
| `GET` | `/api/runs/{run_id}/trace` | Glass-Box execution timeline. |
| `GET` | `/api/runs/{run_id}/market-breakdown` | Title-variant and work-mode breakdown. |
| `GET` | `/api/runs/{run_id}/job-description` | JD lead or market-gap audit. |

**Try the pause and resume from the command line**

```bash
# 1. Start an ambiguous run
curl -X POST http://localhost:8000/api/runs \
  -H "Content-Type: application/json" \
  -d '{"role": "Engineer", "location": "Texas", "currency": "USD"}'

# 2. The response shows the agent's questions. Answer them on the same run_id:
curl -X POST http://localhost:8000/api/runs/<run_id>/clarification \
  -H "Content-Type: application/json" \
  -d '{"answers": ["Backend Software Engineer", "Austin, Texas"]}'
```

> The exact request shapes are defined by the Pydantic models in `app/models/`. The interactive docs at **http://localhost:8000/docs** show them.

---

## 🧪 Testing

```bash
python3 -m pytest -v
```

**116 automated tests** run fully offline (stubs and mocks, **no API calls, no keys needed**) across unit and integration suites. They cover:

- the graph, its routing and both pauses
- Adzuna client retries and error handling
- normalization, deduplication and relevance filtering
- the search-expansion cap
- parallel batch analysis, including more than 200 postings
- salary edge cases, skill merging, confidence and outlook
- brief validation and the fallback chain
- the REST API, the frontend and secret-safety checks

---

## 📂 Sample runs

Two real runs (real Adzuna postings and a real LLM) live in [`samples/`](samples/):

| Folder | Request | What it shows |
| :--- | :--- | :--- |
| [`samples/clear_request/`](samples/clear_request/) | **Data Analyst, Bangalore** | A clear request: skips clarification and goes straight to plan approval. |
| [`samples/ambiguous_request/`](samples/ambiguous_request/) | **Engineer, Texas** | An ambiguous request: pauses, asks questions, then resumes on the same thread. |

Each folder contains `brief.json`, `brief.md`, `run_input.json`, `questions_and_answers.json` and `run_notes.json`.

Regenerate both with your own keys:

```bash
python3 scripts/generate_samples.py
```

---

## ☁️ Deployment

A `Dockerfile` and `render.yaml` are included for a single-instance container host such as Render. See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for the step-by-step guide.

**Important: run exactly one worker.** The checkpointer (`MemorySaver`) lives in the process's memory, so a paused run must be resumed by the same process.

> ℹ️ On Render's **free tier** the service sleeps when idle and restarts clear in-memory state. A run paused before a restart cannot be resumed. Finished reports, postings and traces are stored in SQLite, but on free-tier hosting the disk is also reset on redeploy. For a demo, wake the service before you start.

---

## 🗂️ Project structure

```text
HireStack/
├── app/
│   ├── api/routes/         # FastAPI endpoints (health.py, runs.py)
│   ├── core/               # Settings, exceptions, secret-redacting logging
│   ├── graph/              # StateGraph builder, typed state, routing, nodes/
│   ├── models/             # Pydantic v2 models (requests, postings, brief, trace)
│   ├── services/
│   │   ├── job_search/     # Adzuna client, normalization, dedupe, relevance
│   │   ├── analysis/       # demand, compensation, skills, confidence, outlook
│   │   ├── reporting/      # brief generator, validation, JSON + Markdown renderers, JD audit
│   │   ├── llm/            # Unified Gemini + Groq client with fallback chain
│   │   ├── memory/         # LangGraph Store for user preferences
│   │   ├── runs/           # RunManager (graph streaming, pause/resume)
│   │   └── trace/          # Glass-Box trace recorder
│   ├── storage/            # SQLite persistence
│   ├── tools/              # LangChain @tool search_jobs
│   └── main.py             # FastAPI app + static UI mount
├── frontend/               # HTML, CSS and JS (5 screens, trace, evidence drawer)
├── samples/                # clear_request/ and ambiguous_request/ outputs
├── scripts/                # generate_samples.py
├── tests/                  # 116 offline unit and integration tests
├── docs/                   # ARCHITECTURE, DEPLOYMENT, DEMO_WALKTHROUGH, TECHNICAL_WRITEUP
├── .env.example            # Safe credential template
├── Dockerfile · render.yaml · requirements.txt · run.py
└── README.md
```

---

## ✅ Assessment checklist

How HireStack maps to the Talent Market Scout assessment:

| Requirement | Status | Where |
| :--- | :-: | :--- |
| LangGraph `StateGraph` with typed state | ✅ | `app/graph/state.py`, `builder.py` |
| `interrupt()` and `Command(resume=...)` clarification pause | ✅ | `nodes/clarity_node.py`, `services/runs/manager.py` |
| Checkpointer, same-thread resume | ✅ | `MemorySaver`, `thread_id == run_id` |
| Conditional edges: clarify or skip, enough postings or broaden (max 2) | ✅ | `app/graph/routing.py` |
| `@tool` jobs API bound to the model | ✅ | `app/tools/job_search_tool.py`, `nodes/search_node.py` |
| Pydantic structured output | ✅ | `app/models/market_brief.py` |
| Demand, compensation and skills analysis | ✅ | `app/services/analysis/` |
| Confidence tags and hiring outlook | ✅ | `confidence.py`, `hiring_outlook.py` |
| JSON and Markdown brief with run notes | ✅ | `app/services/reporting/` |
| Edge cases (200+ postings, niche roles, vague input, bad salaries, API errors) | ✅ | covered by tests |
| Web UI that handles the pause | ✅ | `frontend/` |
| Second pause (plan approval) | ✅ | `nodes/search_plan_node.py` |
| Parallel analysis with `Send` | ✅ | `routing.py`, `analyze_skill_batch` |
| Retry or fallback model | ✅ | `services/llm/factory.py` |
| Long-term memory with a LangGraph Store | ✅ | `services/memory/store.py` |
| Two sample runs | ✅ | `samples/` |
| README, `.env.example`, write-up, demo walkthrough | ✅ | this file, `docs/` |
| Deployed link | ⏳ | see [Deployment](#-deployment) |

---

## ⚠️ Known limitations (honest list)

- **Process-local checkpoints and Store.** `MemorySaver` and `InMemoryStore` reset when the server restarts. Paused runs and saved preferences do not survive a restart, and multiple workers need sticky routing or a durable backend (such as Postgres). Reports, postings and traces are saved in SQLite.
- **Adzuna descriptions are short snippets.** Skills mentioned only deeper in a full posting are missed, so skill percentages are often low and many skills end up tagged Low confidence. Full-page descriptions or a second jobs source would help.
- **The hiring outlook is a heuristic.** It scores posting volume, employer count and skill prevalence. It does not measure candidate supply, applicants or time-to-hire, and a busy large-city search can land on "Hard to fill" for common roles.
- **Salary data is thin.** Many postings have no pay, predicted pay (excluded) or no pay period (never guessed). Small samples are tagged Low confidence, and a salary band is only recommended with at least 3 comparable observations.
- **No currency conversion.** Mixed-currency postings are excluded instead of being converted with invented exchange rates.
- **Search quality depends on Adzuna.** Coverage varies by country and city, and job ads are only a proxy for the real market.
- **Offline tests.** The 116 tests use stubs. Live Gemini, Groq and Adzuna behaviour was verified through the sample runs, not through automated tests.

### 🔭 What's next

Durable checkpointing and preference storage (PostgresSaver and PostgresStore), full-description fetching and a second job-board adapter, supply-side signals for a true hiring-difficulty estimate, and a richer outlook model.

---

## 📚 Documentation

| Doc | Contents |
| :--- | :--- |
| [`docs/TECHNICAL_WRITEUP.md`](docs/TECHNICAL_WRITEUP.md) | One-page write-up: architecture, human-in-the-loop, failure modes, what's next. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Full node-by-node graph and state schema. |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Deploying to Render with a single worker. |
| [`docs/DEMO_WALKTHROUGH.md`](docs/DEMO_WALKTHROUGH.md) | Script for the 2 to 3 minute demo video. |
| [`samples/README.md`](samples/README.md) | About the two sample runs. |

---

<div align="center">

**HireStack** · _Talent market intelligence before the job ad._

Built with LangGraph, LangChain, FastAPI, Pydantic, Gemini and Adzuna.

</div>