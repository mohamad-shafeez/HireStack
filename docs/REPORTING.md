# Reporting, Validation, and Export Pipeline

HireStack turns analyzed job-posting data into a structured **MarketBrief** and renders it consistently in both **JSON** and **Markdown**. Every number, confidence tag, and evidence reference is verified in Python so the final brief matches the underlying dataset.

## Final MarketBrief Structure

`MarketBrief` (defined in `app/models/market_brief.py`) contains all five core sections plus Feature A, Feature B, and evidence metadata:

1. **Market Overview (`summary`, `demand_and_volume`, `compensation`, `skills`)**: A 2–3 sentence executive summary backed by deterministic demand, compensation, and skill metrics.
2. **Market Insights (`insights`)**: Individual findings, each carrying a validated `ConfidenceLevel` (`High`, `Medium`, or `Low`), its own `supporting_posting_count`, and verified `evidence_ids`.
3. **Hiring Recommendations (`recommendations`)**: Suggested job title, recommended salary band (using the middle 50% range when at least 3 comparable non-predicted observations exist, or an explicit unavailable message otherwise), and the top 5 recurring skills.
4. **Hiring Outlook (`hiring_outlook`)**: Exactly one `HiringOutlookLevel` (`Favourable`, `Competitive`, or `Hard to fill`) with a one-line explanation noting that job ads measure posting-side demand pressure rather than candidate supply.
5. **Run Notes (`run_notes`)**: Clarification questions and answers, total postings analysed, skill-extraction coverage percentage, search-plan assumptions, search limitations, failed batches, and methodology caveats.
6. **Feature A (`title_and_work_mode_breakdown`)**: Deterministic slices grouped by title variant and work mode.
7. **Feature B (`job_description`)**: Either a Mode 1 Client-Ready Job Ad Lead or a Mode 2 Existing JD Market-Gap Audit.
8. **Evidence References (`evidence_references`)**: Normalized metadata for referenced postings (ready for Batch 6 Feature C).

## JSON and Markdown Generation

- **JSON (`app/services/reporting/json_renderer.py`)**: Serializes the validated Pydantic `MarketBrief` directly with `model_dump_json(indent=2)`. Round-trip parsing via `parse_brief_json()` reconstructs the exact model.
- **Markdown (`app/services/reporting/markdown_renderer.py`)**: Deterministically formats the exact same validated `MarketBrief` object into a readable report covering every section, including Feature A and Feature B. Because Markdown is rendered strictly from the validated Pydantic object, JSON and Markdown never drift out of sync.

## Validation, Bounded Retry, and Safe Fallback

`generate_validated_market_brief()` (`app/services/reporting/brief_generator.py`) protects report quality in four steps:

1. **Primary LLM Narrative Synthesis with Bounded Retries**: Calls `generate_brief_narrative()` for concise executive wording up to `BRIEF_GENERATION_MAX_RETRIES + 1` times (default: 3 total attempts). Each attempt is validated by `validate_market_brief()`, which checks metric consistency, confidence enums, outlook enum, and verifies that every `evidence_id` belongs to the current run's collected postings.
2. **Optional Fallback Model**: If the primary model fails all retries and `LLM_FALLBACK_MODEL` is configured, HireStack attempts one structured call on the fallback model.
3. **Deterministic Python Fallback**: If both models fail (or no fallback model is configured), HireStack assembles a complete, validated `MarketBrief` deterministically in Python from `MarketMetrics`, marking `report_status = "generated_with_fallback"` and `generation_mechanism = "deterministic_fallback"`.
4. **Honest Status Reporting**: Runs complete with one of `generated`, `generated_with_limitations`, `generated_with_fallback`, or `failed`.

## SQLite Report Storage

`DatabaseManager` (`app/storage/database.py`) stores reports in a dedicated `run_reports` table, separate from LangGraph checkpoints and user preferences:

- Stores `run_id` (primary key), `report_status`, `generation_mechanism`, `brief_json`, `markdown_text`, `created_at`, and `updated_at`.
- Uses `INSERT ... ON CONFLICT(run_id) DO UPDATE` so retrying a graph node updates the existing row instead of duplicating reports.
- Evidence lookups (`GET /api/runs/{run_id}/evidence/{posting_id}`) read strictly from the requested run's postings (in graph state or the existing `run_postings` table) without duplicating posting payloads.

## API Endpoints

- `GET /api/runs/{run_id}/brief` — Validated JSON `MarketBrief` (`409` if run has not finished reporting, `404` if run is unknown).
- `GET /api/runs/{run_id}/brief/markdown` — Deterministic `text/markdown` report.
- `GET /api/runs/{run_id}/brief/download?format=json|markdown` — File download with `Content-Disposition: attachment` (`422` for unsupported formats).
- `GET /api/runs/{run_id}/evidence/{posting_id}` — Single normalized `JobPosting` strictly scoped to `run_id` (`404` if the posting does not belong to that run).
- `GET /api/runs/{run_id}/market-breakdown` — Feature A breakdown slices.
- `GET /api/runs/{run_id}/job-description` — Feature B Job Ad Lead or Market-Gap Audit.
