# Sample Runs — HireStack

**Current Status:** `GENERATED` — both required live sample runs have been generated from real Adzuna + Google Gemini (`gemini-3.5-flash-lite`) executions:
- [`samples/clear_request/`](clear_request/) — **77** relevant postings (`report_status: generated`, `generation_mechanism: primary_llm`)
- [`samples/ambiguous_request/`](ambiguous_request/) — **58** relevant postings (`report_status: generated`, `generation_mechanism: primary_llm`)

Per the Joveo assessment and Batch 6 strict rules, sample runs **must** use real Adzuna job postings and a real LLM provider—synthetic test fixtures are never substituted as production sample outputs.

## Required Sample Runs

1. **`samples/clear_request/`** — *"Data Analyst, Bangalore"*
   - Skips clarification, pauses for human search-plan approval, queries live Adzuna postings, runs parallel batch analysis, and saves:
     - `run_input.json`
     - `questions_and_answers.json` (recording that clarification was skipped)
     - `brief.json`
     - `brief.md`
     - `run_notes.json`
2. **`samples/ambiguous_request/`** — *"Engineer, Texas"*
   - Detects ambiguity, pauses at LangGraph `interrupt()`, accepts clarification answers on the exact same `thread_id` via `Command(resume=...)`, pauses for search-plan approval, queries live Adzuna postings, and saves the same five files with the actual questions and answers.

## How to Generate Both Samples Locally

1. Configure `.env` in the repository root with valid credentials (never commit `.env`):
   ```bash
   cp .env.example .env
   # Set GEMINI_API_KEY, LLM_MODEL, ADZUNA_APP_ID, ADZUNA_APP_KEY
   # Optional fallback: GROQ_API_KEY, LLM_FALLBACK_PROVIDER=groq, LLM_FALLBACK_MODEL
   ```
2. Run the sample generator from the repository root:
   ```bash
   python3 scripts/generate_samples.py
   ```
3. Inspect the generated `samples/clear_request/` and `samples/ambiguous_request/` folders to verify real posting counts, source URLs, and honest run notes.
