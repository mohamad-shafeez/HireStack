"""LangChain @tool wrapping the JobsAPIClient for model-directed tool calling."""

from __future__ import annotations

import json
import logging
from typing import Optional

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.core.exceptions import (
    ConfigurationError,
    JobsAPIError,
    JobsAPIRateLimitError,
)
from app.services.job_search.adzuna_client import JobsAPIClient, resolve_adzuna_country
from app.services.job_search.normalization import normalize_adzuna_job

logger = logging.getLogger("talent_market_scout.tools.job_search_tool")


class SearchJobsInput(BaseModel):
    """Validated arguments accepted by the LangChain ``search_jobs`` tool."""

    query: str = Field(
        ...,
        min_length=2,
        max_length=150,
        description="Job title or role query to search for (e.g., 'Data Analyst').",
    )
    location: str = Field(
        ...,
        min_length=2,
        max_length=150,
        description="Approved geographic location to search in (e.g., 'Bangalore').",
    )
    date_range_days: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Maximum age of job postings in days.",
    )
    max_results: int = Field(
        default=50,
        ge=1,
        le=200,
        description="Maximum number of postings to retrieve for this query.",
    )


def create_search_jobs_tool(
    jobs_client: JobsAPIClient,
    *,
    explicit_country: Optional[str] = None,
    default_country: Optional[str] = None,
) -> BaseTool:
    """Create a real LangChain ``@tool`` backed by the injected ``JobsAPIClient``.

    Adzuna country selection is resolved deterministically inside the application
    from ``explicit_country``, approved ``location``, and configured
    ``default_country`` (``ADZUNA_COUNTRY``) rather than exposed as a nullable
    schema field for the LLM to invent. Credentials are never passed through tool
    arguments or returned in tool responses.
    """

    @tool("search_jobs", args_schema=SearchJobsInput)
    def search_jobs(
        query: str,
        location: str,
        date_range_days: int = 30,
        max_results: int = 50,
    ) -> str:
        """Search real job advertisements via Adzuna and return normalized postings as JSON."""
        fallback_country = (
            default_country
            or getattr(getattr(jobs_client, "_settings", None), "adzuna_country", None)
            or "in"
        )
        try:
            resolved_country = resolve_adzuna_country(
                location,
                explicit_country=explicit_country,
                default_country=fallback_country,
            )
            fetch_result = jobs_client.search_jobs(
                query=query,
                location=location,
                date_range_days=date_range_days,
                max_results=max_results,
                country=resolved_country,
            )
        except (ConfigurationError, JobsAPIRateLimitError, JobsAPIError) as exc:
            logger.warning("search_jobs tool encountered %s: %s", exc.error_code, exc.message)
            return json.dumps(
                {
                    "status": "failed",
                    "error_code": exc.error_code,
                    "error_message": exc.message,
                    "query": query,
                    "location": location,
                    "date_range_days": date_range_days,
                    "pages_fetched": 0,
                    "http_retries_used": 0,
                    "raw_count": 0,
                    "postings": [],
                    "warnings": [exc.message],
                }
            )

        normalized_postings = []
        warnings = list(fetch_result.warnings)
        seen_warnings = set(warnings)

        for raw_job in fetch_result.raw_jobs:
            posting, item_warnings = normalize_adzuna_job(
                raw_job,
                country=fetch_result.country,
            )
            if posting is not None:
                normalized_postings.append(posting.model_dump(mode="json"))
            for warning in item_warnings:
                if warning not in seen_warnings:
                    seen_warnings.add(warning)
                    warnings.append(warning)

        status = (
            "partial"
            if fetch_result.partial_failure
            else ("succeeded" if normalized_postings else "empty")
        )

        return json.dumps(
            {
                "status": status,
                "error_code": None,
                "error_message": None,
                "query": fetch_result.query,
                "location": fetch_result.location,
                "country": fetch_result.country,
                "date_range_days": date_range_days,
                "pages_fetched": fetch_result.pages_fetched,
                "http_retries_used": fetch_result.http_retries_used,
                "total_available_count": fetch_result.total_available_count,
                "raw_count": len(fetch_result.raw_jobs),
                "postings": normalized_postings,
                "warnings": warnings,
            }
        )

    return search_jobs
