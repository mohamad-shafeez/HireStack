# Title/Work-Mode Breakdown (Feature A) and Job Description Tool (Feature B)

Batch 5 adds two practical pre-launch tools directly on top of the postings already collected and analyzed in Batches 3 and 4.

## Feature A: Title-Variant & Work-Mode Breakdown

Implemented in `app/services/analysis/breakdown.py` and executed by the `build_breakdown` LangGraph node.

### How It Works
- **Zero extra API calls and zero extra LLM calls**: Operates 100% in deterministic Python on the postings already retained in `AgentState["postings"]`.
- **Title-Variant Mapping**: Matches each posting title conservatively against the approved `primary_title` and `alternative_titles` (longest normalized variant first so `"Business Data Analyst"` matches before `"Data Analyst"`). Unmatched titles are placed honestly into `"Other / Unclassified"`.
- **Work-Mode Grouping**: Groups postings into `On-site`, `Hybrid`, `Remote`, or `Unknown / Not specified` without guessing missing fields.
- **Exact Salary Math**: Reuses `calculate_compensation_metrics()` for every slice, so predicted salaries (`salary_is_predicted=True`), missing salaries, unknown currencies, unknown periods, and incomplete ranges are excluded identically to the main compensation summary.

## Feature B: Job Ad Lead & Existing JD Market-Gap Audit

Implemented in `app/services/reporting/jd_audit.py` and executed by the `build_job_description` LangGraph node.

### Mode 1: Client-Ready Job Ad Lead (`mode = "generated_lead"`)
Used when the user does **not** paste an existing job description:
- Uses the approved job title, top market-demanded skills, and the recommended salary band (or an honest note when comparable non-predicted salary data is unavailable).
- Includes explicit `[Company Name]` and client-input placeholders so the recruiter knows exactly what company-specific details still require review.

### Mode 2: Existing JD Market-Gap Audit (`mode = "existing_jd_audit"`)
Used when the user pastes an existing draft JD in `existing_jd`:
- **Skill Detection & Alias Normalization**: Extracts explicitly mentioned skills from the JD (via `extract_jd_details` with a deterministic regex fallback if the LLM call fails) and normalizes every skill through the same `normalize_skill_name()` alias map used in Batch 4 (for example, `"Postgres"` matches market demand for `"PostgreSQL"`).
- **Missing High-Demand Skills**: Compares normalized JD skills against the top market skills, reporting exact market posting counts and percentages for both present and missing skills.
- **Salary Transparency Audit**: Detects genuine compensation statements using conservative currency/range patterns while ignoring years of experience (e.g., `"3-5 years"`), phone numbers, and job IDs. Compares the JD's salary disclosure against the market's non-predicted salary rate.
- **Evidence-Backed Improvements**: Suggests concrete additions grounded strictly in collected market evidence—never inventing company benefits, team size, or unverified pay bands.
