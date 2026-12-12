"""Conservative, idempotent job posting deduplication service."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, Field

from app.models.postings import JobPosting

_TRACKING_PARAM_PREFIXES = ("utm_",)
_TRACKING_PARAM_NAMES = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "source",
    "v",
    "s",
    "se",
}


def normalize_text_token(value: str | None) -> str:
    """Normalize case, whitespace, and punctuation for conservative fingerprinting."""
    if not value:
        return ""
    lowered = value.strip().lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def canonicalize_url(url: str | None) -> str | None:
    """Strip tracking query parameters and fragments without changing job identity."""
    if not url or not url.strip():
        return None
    parts = urlsplit(url.strip())
    if not parts.scheme or not parts.netloc:
        return url.strip().lower()

    kept_params = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_PARAM_NAMES
        and not any(k.lower().startswith(prefix) for prefix in _TRACKING_PARAM_PREFIXES)
    ]
    kept_params.sort()
    normalized_path = parts.path.rstrip("/") or "/"
    return urlunsplit(
        (
            parts.scheme.lower(),
            parts.netloc.lower(),
            normalized_path,
            urlencode(kept_params),
            "",  # drop fragment
        )
    )


class DeduplicationResult(BaseModel):
    """Structured output of conservative posting deduplication."""

    total_input: int = Field(default=0, ge=0)
    unique_postings: list[JobPosting] = Field(default_factory=list)
    duplicate_count: int = Field(default=0, ge=0)
    duplicate_reasons: dict[str, int] = Field(default_factory=dict)


def deduplicate_postings(postings: list[JobPosting]) -> DeduplicationResult:
    """Conservatively remove duplicate job postings in a strict 3-tier order:

    1. ``(source, source_job_id)`` when ``source_job_id`` is present.
    2. Canonicalized ``original_url`` when present.
    3. Normalized ``(title, company, location)`` fingerprint — ONLY when ``company``
       is present, so two distinct vacancies with missing company names are not
       accidentally merged.
    """
    seen_source_ids: set[tuple[str, str]] = set()
    seen_urls: set[str] = set()
    seen_fingerprints: set[tuple[str, str, str]] = set()

    unique: list[JobPosting] = []
    reasons: dict[str, int] = {}
    duplicates = 0

    for posting in postings:
        matched_reason: str | None = None

        source_key = (
            (posting.source.lower(), posting.source_job_id.strip())
            if posting.source_job_id
            else None
        )
        canonical_url = canonicalize_url(posting.original_url)

        norm_title = normalize_text_token(posting.title)
        norm_company = normalize_text_token(posting.company)
        norm_location = normalize_text_token(posting.location)
        fingerprint = (
            (norm_title, norm_company, norm_location)
            if norm_title and norm_company
            else None
        )

        if source_key and source_key in seen_source_ids:
            matched_reason = "source_job_id"
        elif canonical_url and canonical_url in seen_urls:
            matched_reason = "canonical_url"
        elif fingerprint and fingerprint in seen_fingerprints:
            matched_reason = "title_company_location_fingerprint"

        if matched_reason:
            duplicates += 1
            reasons[matched_reason] = reasons.get(matched_reason, 0) + 1
            continue

        if source_key:
            seen_source_ids.add(source_key)
        if canonical_url:
            seen_urls.add(canonical_url)
        if fingerprint:
            seen_fingerprints.add(fingerprint)
        unique.append(posting)

    return DeduplicationResult(
        total_input=len(postings),
        unique_postings=unique,
        duplicate_count=duplicates,
        duplicate_reasons=reasons,
    )
