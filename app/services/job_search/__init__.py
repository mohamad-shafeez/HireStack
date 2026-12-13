"""Job search adapter, normalization, deduplication, and relevance services."""

from app.services.job_search.adzuna_client import (
    AdzunaClient,
    AdzunaFetchResult,
    JobsAPIClient,
    normalize_adzuna_country_code,
    resolve_adzuna_country,
)
from app.services.job_search.deduplication import (
    DeduplicationResult,
    canonicalize_url,
    deduplicate_postings,
)
from app.services.job_search.normalization import normalize_adzuna_job
from app.services.job_search.relevance import (
    RelevanceFilterResult,
    filter_relevant_postings,
)

__all__ = [
    "AdzunaClient",
    "AdzunaFetchResult",
    "DeduplicationResult",
    "JobsAPIClient",
    "RelevanceFilterResult",
    "canonicalize_url",
    "deduplicate_postings",
    "filter_relevant_postings",
    "normalize_adzuna_country_code",
    "normalize_adzuna_job",
    "resolve_adzuna_country",
]
