# Adzuna Jobs API Integration

HireStack uses the official **Adzuna Jobs API v1** to fetch real job postings without scraping restricted websites.

Official documentation verified during implementation:
- Overview: `https://developer.adzuna.com/overview`
- Search Endpoint: `https://developer.adzuna.com/docs/search`

---

## 1. Getting Credentials

1. Sign up for a free developer account at [developer.adzuna.com](https://developer.adzuna.com/).
2. Create an application to obtain your `Application ID` and `Application Key`.
3. Add them to your local `.env` file (never commit `.env` to git):

```env
ADZUNA_APP_ID=your_app_id
ADZUNA_APP_KEY=your_app_key
ADZUNA_COUNTRY=in
```

HireStack starts safely without these variables set. If you trigger a live job search without them, `AdzunaClient` raises a clear `ConfigurationError` instead of crashing at import time.

---

## 2. Endpoint and Parameters

Adzuna's search endpoint is:

```text
GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}
```

- `{country}` is a 2-letter ISO country code supported by Adzuna (for example `in`, `us`, `gb`, `ca`, `au`, `sg`, `de`). HireStack resolves the country from the approved location text (such as `Bangalore` -> `in`, `Austin, Texas` -> `us`, `London` -> `gb`) and falls back to `ADZUNA_COUNTRY`.
- `{page}` is 1-indexed (`1`, `2`, `3`, ...).

Query parameters sent by `AdzunaClient`:

| Parameter | Purpose |
| :--- | :--- |
| `app_id` | Adzuna Application ID (never written to logs or SQLite) |
| `app_key` | Adzuna Application Key (never written to logs or SQLite) |
| `what` | Job title or search query string |
| `where` | Approved city or region |
| `results_per_page` | Bounded by `ADZUNA_RESULTS_PER_PAGE` (up to Adzuna's max of 50) |
| `max_days_old` | Matches `SearchPlan.date_range_days` |
| `content-type` | `application/json` (alongside `Accept: application/json` header) |

---

## 3. Configuration Variables

| Variable | Default | Description |
| :--- | :---: | :--- |
| `ADZUNA_APP_ID` | `None` | Adzuna API Application ID |
| `ADZUNA_APP_KEY` | `None` | Adzuna API Application Key (`SecretStr`) |
| `ADZUNA_COUNTRY` | `in` | Fallback 2-letter Adzuna country code |
| `ADZUNA_RESULTS_PER_PAGE` | `50` | Number of postings requested per page (1–50) |
| `ADZUNA_MAX_PAGES_PER_QUERY` | `3` | Maximum pages fetched per single query |
| `ADZUNA_TIMEOUT_SECONDS` | `15.0` | HTTP request timeout in seconds |
| `ADZUNA_MAX_HTTP_RETRIES` | `2` | Maximum retries for transient HTTP errors |

---

## 4. Response Fields and Honest Normalization

Adzuna returns a JSON object with `count` (integer) and `results` (list of job objects). `normalize_adzuna_job` in `app/services/job_search/normalization.py` maps them into `JobPosting`:

| Adzuna Field | `JobPosting` Field | Notes |
| :--- | :--- | :--- |
| `id` | `source_job_id` | Used for Tier-1 deduplication and `posting_id` |
| `title` | `title` | Required; records without a title are skipped with a warning |
| `company.display_name` | `company` | `None` when omitted by Adzuna |
| `location.display_name` | `location` | `None` when omitted by Adzuna |
| `description` | `description` | Stored as-is (Adzuna returns snippets, not guaranteed full JDs) |
| `created` | `posted_at` | Parsed as UTC ISO-8601 datetime (`None` if missing) |
| `salary_min` / `salary_max` | `salary_min` / `salary_max` | Raw numeric bounds (`None` if omitted) |
| `salary_is_predicted` | `salary_is_predicted` | Preserved as boolean (`0`/`1`); emits a disclosure warning when `True` |
| `contract_time`, `contract_type` | `employment_type` | Combined cleanly when present |
| `redirect_url` | `original_url` | Clickable link to the original posting |

Fields Adzuna does **not** explicitly provide per record (`salary_currency`, `salary_period`, `work_mode`) are left as `None` rather than guessed.

---

## 5. Known API Limitations

- **Description excerpts**: Adzuna's search results contain shortened snippets rather than full job descriptions.
- **Predicted salaries**: When an employer does not list a salary, Adzuna may return an estimated range with `salary_is_predicted: "1"`. HireStack records this flag so downstream compensation analysis (Batch 4) can separate employer-disclosed pay from estimates.
- **No explicit currency or pay period per item**: Because Adzuna does not attach a currency code or period field to each job object, Batch 3 keeps `salary_currency=None` and `salary_period=None`.

---

## 6. Common Errors and Retry Behaviour

| Condition | Behaviour | Retried? |
| :--- | :--- | :---: |
| Missing `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` | Raises `ConfigurationError` immediately | No |
| HTTP `401` / `403` | Raises `ConfigurationError` immediately | No |
| HTTP `400` / other permanent `4xx` | Raises `JobsAPIError` immediately | No |
| HTTP `429` (Rate Limit) | Honors `Retry-After` header (or exponential backoff), raises `JobsAPIRateLimitError` if exhausted | Yes (bounded) |
| HTTP `5xx` or network timeout | Exponential backoff up to `ADZUNA_MAX_HTTP_RETRIES`, raises `JobsAPIError` if exhausted | Yes (bounded) |
| Malformed JSON or missing `results` list | Raises `JobsAPIError` immediately | No |
| Page 2+ fails after Page 1 succeeded | Keeps Page 1 postings, sets `partial_failure=True`, and records a warning | Page 2 retried if transient |
