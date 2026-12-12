# Demo Walkthrough Script — HireStack (2–3 Minutes)

This walkthrough is designed for a crisp **2–3 minute screen recording** (using OBS, Loom, or your preferred local screen recorder). No recording link is invented here—record locally once your `.env` has live Adzuna and Gemini/Groq keys.

## Pre-Recording Checklist

- [ ] `.env` configured locally with `GEMINI_API_KEY`, `LLM_MODEL`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` (and optional `GROQ_API_KEY` + `LLM_FALLBACK_PROVIDER=groq` + `LLM_FALLBACK_MODEL`).
- [ ] Start HireStack locally: `uvicorn app.main:app --reload`
- [ ] Open `http://127.0.0.1:8000` in a clean browser window (1280×800 or 1440×900, no sensitive tabs visible).
- [ ] Confirm `/health` returns `status: ok` and never open `.env` on camera.

## Primary Demo Path — Clear Request (~2 Minutes)

1. **Open HireStack (0:00–0:10):** Show Screen 1 (*New Hiring Request*).
2. **One-Sentence Pitch (0:10–0:20):** *"HireStack is a LangGraph-powered talent market scout that delivers evidence-backed demand, compensation, and skill intelligence before you write a job ad."*
3. **Submit a Clear Request (0:20–0:35):** Enter **Role:** `Data Analyst`, **Location:** `Bangalore`, **Currency:** `INR`, and click **Start Research**. Point out that because the request is specific, HireStack skips clarification automatically.
4. **Review the Search Plan & HITL Approval Pause (0:35–0:55):** Show Screen 3 (*Approve Search Plan*). Explain that LangGraph paused at a genuine `interrupt()` before touching Adzuna so a recruiter can inspect, edit, or reject the titles, location, and date window. Click **Approve & Search**.
5. **Show Real Job Search & Parallel Analysis (0:55–1:15):** Point out Screen 4 showing real Adzuna postings collected via the model-directed `@tool` loop, deduplication counts, and parallel LangGraph `Send` batch analysis.
6. **Walk Through the Market Brief Dashboard (1:15–1:45):** On Screen 5 (*05 Market Brief*), scroll through the Executive Summary, Posting-Side Hiring Outlook (highlighting the explicit demand-only caveat), Non-Predicted Compensation Benchmarks, Top Skills, Feature A (*Title-Variant & Work-Mode Breakdown*, 0 extra API calls), Feature B (*Job-Ad Lead / JD Audit*), and the **Download JSON** / **Download Markdown** buttons.
7. **Open Clickable Evidence Provenance (1:45–2:05):** Click a confidence badge or supporting-posting count (e.g., *High confidence* or *supporting postings*) on an insight or skill. Show the run-scoped Evidence Drawer listing exact supporting postings with clickable original job URLs.
8. **Open the Glass-Box Execution Trace (2:05–2:25):** Expand **Agent Execution Trace (LangGraph)** at the bottom of Screen 5. Point out the real node sequence, timestamps, measured durations, `interrupt()` / `resumed` markers, tool calls, parallel `Send` batches, and sanitized state diffs.
9. **Briefly Explain Methodology (2:25–2:40):** Highlight the core engineering rule: Gemini (with Groq fallback) handles language tasks, while pure Python computes every count, percentile, confidence tag, and outlook so nothing is fabricated.

## Secondary Short Path — Ambiguous Request (~30–45 Seconds)

1. Click **New Research**, enter **Role:** `Engineer`, **Location:** `Texas`, and submit.
2. Show Screen 2 (*Clarify Hiring Request*): HireStack detects ambiguity and pauses at `interrupt()` with 1–3 targeted questions.
3. Answer *"Backend Software Engineer (Python)"* and *"Austin, Texas"*, then submit.
4. Show that HireStack resumes the **exact same `run_id` / `thread_id`** via `Command(resume=...)` and transitions smoothly to the tailored Search Plan approval screen.
