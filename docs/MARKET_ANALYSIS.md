# Market Analysis Methodology — HireStack

This document explains the exact formulas, assumptions, and exclusion rules implemented in `app/services/analysis/`. Every numerical figure in HireStack is computed deterministically in Python from the retained `JobPosting` records—the LLM is never asked to compute counts, medians, percentiles, or confidence scores.

## 1. Parallel Batching & LangGraph `Send`

After Batch 3 collects, deduplicates, and filters postings, Batch 4 splits the retained postings into fixed-size batches (`ANALYSIS_BATCH_SIZE`, default `50`) in `app/services/analysis/batching.py`:

- **0 postings:** Returns an empty batch list and routes straight to `aggregate_analysis` without spawning worker nodes.
- **1–50 postings:** 1 batch.
- **200 postings:** 4 batches of 50.
- **201 postings:** 5 batches (`[50, 50, 50, 50, 1]`).
- **500 postings:** 10 batches of 50.

`make_dispatch_analysis_batches` (`app/graph/routing.py`) returns a list of `langgraph.types.Send("analyze_skill_batch", worker_state)` objects. LangGraph executes those workers in parallel, bounded by `ANALYSIS_MAX_CONCURRENCY` (default `4`, passed via `config["max_concurrency"]`).

Each worker extracts explicitly mentioned skills for its subset using `ScoutLLMClient.extract_skills_for_batch` with up to `ANALYSIS_BATCH_MAX_RETRIES` (default `1`) retries on transient failures. Parallel worker outputs merge into `AgentState.batch_results` via the idempotent `_merge_batch_results` reducer, which deduplicates by `batch_id` and sorts stably by `batch_index`. If a batch fails, its ID is recorded in `failed_batch_ids` rather than crashing the run or fabricating skills.

## 2. Demand & Volume Analysis (`app/services/analysis/demand.py`)

All demand metrics are calculated against a recorded UTC `reference_date_utc`:

- **Total relevant postings:** `len(unique_postings)` (deduplicated by `posting_id`).
- **Dated vs. missing dates:** Postings with `posted_at is not None` vs. `None`.
- **Date coverage %:** `round((dated_postings_count / total_relevant_postings) * 100, 2)` (or `0.0` if 0 postings).
- **Recent postings count:** Number of dated postings with age `<= 7` days from `reference_date_utc`.
- **Recency breakdown buckets:**
  - `last_7_days`: age `<= 7` days (including future-skewed timestamps clamped at `>= 0`).
  - `8_to_14_days`: `7 < age <= 14` days.
  - `15_to_30_days`: `14 < age <= 30` days.
  - `older_than_30_days`: `age > 30` days.
  - `missing_date`: `posted_at is None`.
- **Employer normalization (`normalize_employer_name`):** Trims leading/trailing whitespace, collapses internal whitespace, and groups case-insensitively while keeping the most common original casing as the display label. Distinct names like `"Acme Labs"` and `"Acme Global"` are never merged.
- **Top employers & concentration:** Top 10 employers sorted by `(-posting_count, company_name)`. `employer_concentration_top3_pct` is `round((sum_top_3_counts / total_relevant_postings) * 100, 2)`.

## 3. Compensation Analysis (`app/services/analysis/compensation.py`)

Raw job-board salary fields are noisy. HireStack uses strict, conservative rules so numbers stay defensible:

### A. Provenance Separation (Non-Predicted vs. Predicted Salaries)
Using `JobPosting.salary_is_predicted`, every posting falls into exactly one bucket:
1. **Non-predicted salary** (`salary_is_predicted is False` and at least one salary bound present) — represents salaries returned by Adzuna as non-predicted (typically employer-listed). We use the term **non-predicted salary** because job-board aggregators flag predicted vs. non-predicted values rather than guaranteeing direct employer verification on every listing.
2. **Adzuna-predicted salary** (`salary_is_predicted is True`) — **never** counted as a non-predicted salary and **excluded** from comparable statistics.
3. **Unknown provenance** (`salary_is_predicted is None` with a salary value) — **never** assumed non-predicted and **excluded** from comparable statistics.
4. **No salary** (`salary_min is None and salary_max is None`).

### B. Disclosure Rate Formula
```text
disclosure_rate_pct = round((non_predicted_salary_count / total_postings) * 100, 2)
```
The denominator is **all relevant retained postings**, not just postings that include a salary.

### C. Comparable Pool Rules & Exclusions
A posting enters the comparable annual salary distribution **only** if all four conditions hold:
1. **Non-predicted salary:** `salary_is_predicted is False`.
2. **Single reporting currency:** Currency is known (`salary_currency is not None`) and matches the single `reporting_currency` (the user's `requested_currency` if provided, otherwise the most frequent known currency among non-predicted postings). **HireStack never mixes currencies and never invents exchange rates.** Excluded counts are recorded in `excluded_unknown_currency_count` and `excluded_incompatible_currency_count`.
3. **Known salary period:** `salary_period` is explicitly one of `annual`, `monthly`, `weekly`, or `hourly`. Unknown (`None` or `"unknown"`) periods are **never** assumed annual; they are excluded and counted in `excluded_unknown_period_count`.
   - `annual`: `amount * 1`
   - `monthly`: `amount * 12`
   - `weekly`: `amount * 52`
   - `hourly`: `amount * HOURS_PER_WORK_WEEK * WORK_WEEKS_PER_YEAR` (configurable; defaults `40.0 * 52.0 = 2080` hours/year)
4. **Complete salary range:** Both `salary_min` and `salary_max` are present. Postings with only one endpoint count toward non-predicted salary disclosure and `incomplete_range_count`, but are excluded from midpoint statistics.

### D. Midpoint & Percentile Formulas
- **Posting-level observation:** `annual_midpoint = (annual_min + annual_max) / 2`
- **Percentile method:** Linear interpolation (**Type 7**, identical to NumPy / R default):
  - For sorted values `v[0..n-1]` and percentile `p in [0, 100]`:
  - `idx = (p / 100) * (n - 1)`, `lo = floor(idx)`, `hi = ceil(idx)`, `frac = idx - lo`
  - `value = v[lo] + frac * (v[hi] - v[lo])`
- Reported stats: `min_salary`, `p25_salary`, `median_salary` (p50), `p75_salary`, `max_salary`, and `middle_50_range = [p25_salary, p75_salary]`.
- When `valid_comparable_count == 0`, all numeric salary stats return `None` with explicit reasons in `normalization_notes`.

## 4. Skills Extraction & Normalization (`app/services/analysis/skills.py`)

- **LLM role:** Each parallel batch worker asks Gemini (or the deterministic test stub) to extract only skills explicitly mentioned in each posting's title or description snippet.
- **Hallucination rejection:** Any `posting_id` returned by the LLM that is not in the batch's actual posting IDs is discarded and recorded in `invalid_posting_ids_discarded`.
- **Centralized alias map (`SKILL_ALIAS_MAP`):** Normalizes formatting and spelling variants before counting (for example: `Postgres`/`postgresql` -> `PostgreSQL`, `NodeJS`/`node js` -> `Node.js`, `Java Script` -> `JavaScript`, `k8s` -> `Kubernetes`). Distinct technologies are never merged (`React` stays separate from `React Native`; `Python` stays separate from `PyTorch`).
- **Once-per-posting counting:** Each canonical skill is deduplicated per `posting_id` across all batches before tallying.
- **Percentage formula:** `round((unique_posting_count / total_relevant_postings) * 100, 2)`.
- **Skill extraction coverage %:** `round((analyzed_postings_count / total_relevant_postings) * 100, 2)`, where `analyzed_postings_count` counts only postings from `completed` batches.

## 5. Confidence Engine (`app/services/analysis/confidence.py`)

Every insight candidate carries its own accurate `supporting_posting_count`, `evidence_ids`, calculation basis, limitations, and confidence tag (`High`, `Medium`, or `Low`):

| Confidence | Default Threshold Rule |
| :--- | :--- |
| **High** | `supporting_count >= 30` **and** `coverage_pct >= 80.0%` **and** quality not degraded |
| **Medium** | `10 <= supporting_count <= 29` (or `>= 30` downgraded due to `< 80%` coverage or degraded quality) |
| **Low** | `supporting_count < 10` |

Thresholds are configurable via `CONFIDENCE_HIGH_MIN_POSTINGS`, `CONFIDENCE_MEDIUM_MIN_POSTINGS`, and `CONFIDENCE_MIN_COVERAGE_PCT`. Confidence is always evaluated from **that specific insight's own supporting postings** (for example, a compensation insight backed by 8 comparable non-predicted salaries receives `Low` confidence even when 200 total postings were collected).

## 6. Hiring Outlook Engine (`app/services/analysis/hiring_outlook.py`)

Produces exactly one classification (`Favourable`, `Competitive`, or `Hard to fill`) plus a one-line reason using a transparent posting-side pressure score (0–5):

- **Volume points (0–2):** `>= 50` postings -> `+2`; `>= 20` -> `+1`; else `0`.
- **Employer breadth points (0–2):** `>= 15` unique employers -> `+2`; `>= 6` -> `+1`; else `0`.
- **Core skill concentration points (0–1):** **`>= 3` core skills each appearing in `>= 40%` of postings** -> `+1`; else `0`.
- **Classification mapping:**
  - Score `>= 4` -> **`Hard to fill`**
  - Score `2–3` -> **`Competitive`**
  - Score `0–1` -> **`Favourable`**

**Critical limitation:** Job advertisements measure **employer posting demand**, not candidate supply, active applicant volume, or true time-to-hire. Every outlook reason explicitly states that it is a directional posting-side estimate and notes weak evidence when sample size or coverage is low.

## 7. Feature A — Title-Variant & Work-Mode Breakdown (`app/services/analysis/breakdown.py`)

Added in Batch 5 as a **100% pure-Python** pass over the already collected postings (zero extra Adzuna calls and zero extra LLM calls):

- Groups postings by normalized title variant (for example, `Senior Data Analyst`, `Data Analyst`, `BI Analyst`) and detected work mode (`remote`, `hybrid`, `onsite`, `unspecified`).
- Computes per-slice `posting_count`, `share_of_total_pct`, `salary_disclosed_count` (non-predicted salaries), `median_annual_salary` (strictly using the same single-currency, known-period, complete-range rules), `top_skills`, and `evidence_ids`.
- Sorts slices deterministically by `(-posting_count, title_variant, work_mode)`.

For how these metrics flow into the final `MarketBrief`, hiring recommendations, and Feature B job-description audit, see [docs/REPORTING.md](docs/REPORTING.md) and [docs/JOB_DESCRIPTION_AUDIT.md](docs/JOB_DESCRIPTION_AUDIT.md).

## 8. Known Limitations

- Adzuna often returns description snippets rather than full job descriptions, which can undercount skills mentioned only in full postings.
- Adzuna frequently omits explicit `salary_currency` or `salary_period` metadata; HireStack excludes ambiguous salary records rather than guessing.
- Live Gemini and Adzuna API calls are not executed in offline `pytest` runs; automated verification uses deterministic stubs and `httpx.MockTransport`.
