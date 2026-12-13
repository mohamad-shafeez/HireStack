"""Adzuna Jobs API v1 adapter with pagination, timeouts, and bounded HTTP retries.

Verified against official Adzuna developer documentation:
- https://developer.adzuna.com/overview
- https://developer.adzuna.com/docs/search

Endpoint:
  GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}
Authentication:
  Query parameters ``app_id`` and ``app_key`` (never logged).
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable, Optional, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.countries import (
    COUNTRY_ALIASES,
    SUPPORTED_ADZUNA_COUNTRIES,
    normalize_adzuna_country_code,
)
from app.core.exceptions import (
    ConfigurationError,
    JobsAPIError,
    JobsAPIRateLimitError,
)

logger = logging.getLogger("talent_market_scout.services.job_search.adzuna")

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

_LOCATION_COUNTRY_HINTS: dict[str, str] = {
    **COUNTRY_ALIASES,
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "delhi": "in",
    "hyderabad": "in",
    "pune": "in",
    "chennai": "in",
    "kolkata": "in",
    "texas": "us",
    "austin": "us",
    "dallas": "us",
    "houston": "us",
    "new york": "us",
    "san francisco": "us",
    "seattle": "us",
    "chicago": "us",
    "boston": "us",
    "london": "gb",
    "manchester": "gb",
    "birmingham": "gb",
    "edinburgh": "gb",
    "toronto": "ca",
    "vancouver": "ca",
    "montreal": "ca",
    "sydney": "au",
    "melbourne": "au",
    "berlin": "de",
    "munich": "de",
    "paris": "fr",
    "madrid": "es",
    "barcelona": "es",
    "rome": "it",
    "milan": "it",
    "amsterdam": "nl",
    "vienna": "at",
    "brussels": "be",
    "zurich": "ch",
    "geneva": "ch",
    "sao paulo": "br",
    "mexico city": "mx",
    "auckland": "nz",
    "wellington": "nz",
    "warsaw": "pl",
    "cape town": "za",
    "johannesburg": "za",
}

_HINT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"\b{re.escape(hint)}\b", re.IGNORECASE), code)
    for hint, code in sorted(_LOCATION_COUNTRY_HINTS.items(), key=lambda kv: -len(kv[0]))
)


def resolve_adzuna_country(
    location: str,
    *,
    explicit_country: Optional[str] = None,
    default_country: str = "in",
) -> str:
    """Resolve and validate the Adzuna 2-letter country code without hardcoding one region."""
    if isinstance(explicit_country, str) and explicit_country.strip():
        normalized = normalize_adzuna_country_code(explicit_country)
        if normalized is None:
            raise JobsAPIError(
                f"Unsupported Adzuna country '{explicit_country}'. Supported codes: {', '.join(sorted(SUPPORTED_ADZUNA_COUNTRIES))}.",
                details={"country": explicit_country},
            )
        return normalized

    cleaned_loc = re.sub(r"[._,-]+", " ", (location or "")).strip()
    if cleaned_loc:
        for pattern, code in _HINT_PATTERNS:
            if pattern.search(cleaned_loc):
                return code

    fallback = normalize_adzuna_country_code(default_country)
    if fallback is None:
        raise ConfigurationError(
            f"Unsupported ADZUNA_COUNTRY '{default_country}'. Must be a supported 2-letter Adzuna country code or country name.",
            details={"invalid_env_var": "ADZUNA_COUNTRY", "value": default_country},
        )
    return fallback


class AdzunaFetchResult(BaseModel):
    """Typed result returned by one paginated Adzuna search query."""

    query: str
    location: str
    country: str
    pages_fetched: int = Field(default=0, ge=0)
    total_available_count: Optional[int] = Field(default=None, ge=0)
    http_retries_used: int = Field(default=0, ge=0)
    raw_jobs: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    partial_failure: bool = False


@runtime_checkable
class JobsAPIClient(Protocol):
    """Adapter interface so Adzuna can be swapped or stubbed cleanly in tests."""

    def search_jobs(
        self,
        *,
        query: str,
        location: str,
        date_range_days: int = 30,
        max_results: int = 50,
        country: Optional[str] = None,
    ) -> AdzunaFetchResult:
        """Fetch raw job postings for a single query across bounded pages."""
        ...


class AdzunaClient:
    """HTTPX-based Adzuna Jobs API v1 client with bounded retries and pagination."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: Optional[httpx.BaseTransport] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings
        self._transport = transport
        self._sleep = sleep_fn

    def _get_credentials(self) -> tuple[str, str]:
        app_id = (
            self._settings.adzuna_app_id.get_secret_value().strip()
            if self._settings.adzuna_app_id
            else ""
        )
        app_key = (
            self._settings.adzuna_app_key.get_secret_value().strip()
            if self._settings.adzuna_app_key
            else ""
        )
        if not app_id or not app_key:
            raise ConfigurationError(
                "Adzuna API credentials are missing. Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env.",
                details={"missing_env_vars": ["ADZUNA_APP_ID", "ADZUNA_APP_KEY"]},
            )
        return app_id, app_key

    def _fetch_single_page(
        self,
        client: httpx.Client,
        *,
        country: str,
        page: int,
        params: dict[str, Any],
    ) -> tuple[dict[str, Any], int]:
        """Fetch a single Adzuna page with bounded HTTP retries for transient failures.

        Returns ``(parsed_json, retries_used)``. Never retries 401/403 or other
        permanent 4xx responses. Never logs credentials or full query URLs.
        """
        url = f"{ADZUNA_BASE_URL}/{country}/search/{page}"
        max_retries = self._settings.adzuna_max_http_retries
        retries_used = 0

        for attempt in range(max_retries + 1):
            try:
                response = client.get(
                    url,
                    params=params,
                    headers={"Accept": "application/json"},
                )
            except (httpx.TimeoutException, httpx.NetworkError, httpx.TransportError) as exc:
                if attempt < max_retries:
                    retries_used += 1
                    backoff = min(0.5 * (2**attempt), 4.0)
                    logger.warning(
                        "Adzuna network/timeout error on page %d (retry %d/%d).",
                        page,
                        retries_used,
                        max_retries,
                    )
                    self._sleep(backoff)
                    continue
                raise JobsAPIError(
                    "Adzuna API request timed out or failed due to a network error.",
                    details={"country": country, "page": page, "retries_used": retries_used},
                ) from exc

            status_code = response.status_code

            if status_code in (401, 403):
                # Never retry invalid credentials
                raise ConfigurationError(
                    "Adzuna API authentication failed. Verify ADZUNA_APP_ID and ADZUNA_APP_KEY.",
                    details={"status_code": status_code},
                )

            if status_code == 429:
                if attempt < max_retries:
                    retries_used += 1
                    retry_after_raw = response.headers.get("Retry-After")
                    delay = min(0.5 * (2**attempt), 4.0)
                    if retry_after_raw:
                        try:
                            delay = min(float(retry_after_raw), 10.0)
                        except ValueError:
                            pass
                    logger.warning(
                        "Adzuna HTTP 429 rate limit on page %d (retry %d/%d, wait %.2fs).",
                        page,
                        retries_used,
                        max_retries,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise JobsAPIRateLimitError(
                    "Adzuna API rate limit exceeded after bounded HTTP retries.",
                    details={"status_code": 429, "retries_used": retries_used},
                )

            if 500 <= status_code < 600:
                if attempt < max_retries:
                    retries_used += 1
                    backoff = min(0.5 * (2**attempt), 4.0)
                    logger.warning(
                        "Adzuna server error HTTP %d on page %d (retry %d/%d).",
                        status_code,
                        page,
                        retries_used,
                        max_retries,
                    )
                    self._sleep(backoff)
                    continue
                raise JobsAPIError(
                    f"Adzuna API returned server error HTTP {status_code} after bounded retries.",
                    details={"status_code": status_code, "retries_used": retries_used},
                )

            if 400 <= status_code < 500:
                # Permanent client error — do not retry
                raise JobsAPIError(
                    f"Adzuna API rejected the search request with HTTP {status_code}.",
                    details={"status_code": status_code},
                )

            if status_code != 200:
                raise JobsAPIError(
                    f"Unexpected HTTP status {status_code} from Adzuna API.",
                    details={"status_code": status_code},
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise JobsAPIError(
                    "Adzuna API returned malformed JSON.",
                    details={"country": country, "page": page},
                ) from exc

            if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
                raise JobsAPIError(
                    "Adzuna API returned an unexpected response structure (missing 'results' list).",
                    details={"country": country, "page": page},
                )

            return payload, retries_used

        raise JobsAPIError("Adzuna API request exhausted retry attempts.")

    def search_jobs(
        self,
        *,
        query: str,
        location: str,
        date_range_days: int = 30,
        max_results: int = 50,
        country: Optional[str] = None,
    ) -> AdzunaFetchResult:
        """Fetch paginated job postings from Adzuna for a single query."""
        app_id, app_key = self._get_credentials()
        resolved_country = resolve_adzuna_country(
            location,
            explicit_country=country,
            default_country=self._settings.adzuna_country,
        )
        per_page = min(self._settings.adzuna_results_per_page, 50, max(1, max_results))
        max_pages = self._settings.adzuna_max_pages_per_query

        raw_jobs: list[dict[str, Any]] = []
        warnings: list[str] = []
        pages_fetched = 0
        total_retries = 0
        total_available: Optional[int] = None
        partial_failure = False

        base_params: dict[str, Any] = {
            "app_id": app_id,
            "app_key": app_key,
            "what": query.strip(),
            "where": location.strip(),
            "results_per_page": per_page,
            "max_days_old": date_range_days,
            "content-type": "application/json",
        }

        logger.info(
            "Querying Adzuna country='%s', query='%s', location='%s', max_days_old=%d, max_results=%d.",
            resolved_country,
            query.strip(),
            location.strip(),
            date_range_days,
            max_results,
        )

        with httpx.Client(
            timeout=self._settings.adzuna_timeout_seconds,
            transport=self._transport,
        ) as client:
            for page in range(1, max_pages + 1):
                try:
                    payload, page_retries = self._fetch_single_page(
                        client,
                        country=resolved_country,
                        page=page,
                        params=base_params,
                    )
                    total_retries += page_retries
                except (JobsAPIError, JobsAPIRateLimitError) as exc:
                    if raw_jobs:
                        # Preserve valid earlier pages and disclose partial failure
                        partial_failure = True
                        warnings.append(
                            f"Stopped pagination for '{query}' at page {page}: {exc.message}"
                        )
                        break
                    raise

                pages_fetched += 1
                page_results = payload.get("results") or []
                if isinstance(payload.get("count"), int):
                    total_available = payload["count"]

                if not page_results:
                    break

                remaining = max_results - len(raw_jobs)
                raw_jobs.extend(page_results[:remaining])

                if len(raw_jobs) >= max_results:
                    break
                if total_available is not None and len(raw_jobs) >= total_available:
                    break
                if len(page_results) < per_page:
                    break

        return AdzunaFetchResult(
            query=query.strip(),
            location=location.strip(),
            country=resolved_country,
            pages_fetched=pages_fetched,
            total_available_count=total_available,
            http_retries_used=total_retries,
            raw_jobs=raw_jobs,
            warnings=warnings,
            partial_failure=partial_failure,
        )
