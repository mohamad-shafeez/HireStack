"""Deterministic demand, recency, and employer concentration analysis."""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from app.models.analysis import DemandMetrics
from app.models.postings import JobPosting

_PUNCT_EDGE_RE = re.compile(r"^[\s,.;:!?()\-]+|[\s,.;:!?()\-]+$")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_employer_name(raw_name: Optional[str]) -> Optional[str]:
    """Normalize obvious capitalization/whitespace/punctuation formatting variants.

    Conservative by design: does NOT strip legal suffixes aggressively or merge
    distinct company names that merely look similar.
    """
    if not raw_name or not isinstance(raw_name, str):
        return None
    cleaned = _MULTI_SPACE_RE.sub(" ", raw_name).strip()
    cleaned = _PUNCT_EDGE_RE.sub("", cleaned)
    if not cleaned:
        return None
    return cleaned


def _employer_key(normalized_name: str) -> str:
    """Case-insensitive grouping key for employer aggregation."""
    return re.sub(r"[^\w\s]", "", normalized_name.lower()).strip()


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def calculate_demand_metrics(
    postings: list[JobPosting],
    *,
    date_range_days: int = 30,
    recent_window_days: int = 7,
    reference_date: Optional[datetime] = None,
    top_n_employers: int = 10,
) -> DemandMetrics:
    """Compute deterministic demand, recency distribution, and employer concentration.

    All calculations use UTC timestamps anchored to ``reference_date`` (recorded on
    the returned ``DemandMetrics`` for full auditability).
    """
    ref_dt = _ensure_utc(reference_date) if reference_date is not None else datetime.now(timezone.utc)
    total = len(postings)

    recency_breakdown: dict[str, int] = {
        "last_7_days": 0,
        "8_to_14_days": 0,
        "15_to_30_days": 0,
        "older_than_30_days": 0,
        "missing_date": 0,
    }

    dated_count = 0
    recent_count = 0
    employer_counts: Counter[str] = Counter()
    employer_display: dict[str, Counter[str]] = {}

    for posting in postings:
        # 1. Recency calculation
        if posting.posted_at is None:
            recency_breakdown["missing_date"] += 1
        else:
            dated_count += 1
            posted_utc = _ensure_utc(posting.posted_at)
            age_days = max(0.0, (ref_dt - posted_utc).total_seconds() / 86400.0)
            if age_days <= recent_window_days:
                recent_count += 1
            if age_days <= 7.0:
                recency_breakdown["last_7_days"] += 1
            elif age_days <= 14.0:
                recency_breakdown["8_to_14_days"] += 1
            elif age_days <= 30.0:
                recency_breakdown["15_to_30_days"] += 1
            else:
                recency_breakdown["older_than_30_days"] += 1

        # 2. Employer normalization & counting
        norm_company = normalize_employer_name(posting.company)
        if norm_company:
            key = _employer_key(norm_company)
            if key:
                employer_counts[key] += 1
                employer_display.setdefault(key, Counter())[norm_company] += 1

    missing_date_count = recency_breakdown["missing_date"]
    date_coverage_pct = round((dated_count / total) * 100.0, 2) if total > 0 else 0.0

    # Deterministic ordering: count descending, then canonical display name ascending
    ranked_employers = sorted(
        employer_counts.items(),
        key=lambda item: (-item[1], employer_display[item[0]].most_common(1)[0][0].lower()),
    )

    top_employers: list[dict[str, int | str]] = []
    for key, count in ranked_employers[:top_n_employers]:
        # Pick the most common capitalization (tie-break alphabetically)
        best_display = sorted(
            employer_display[key].items(),
            key=lambda kv: (-kv[1], kv[0]),
        )[0][0]
        top_employers.append({"company": best_display, "posting_count": count})

    employer_concentration_top3_pct: Optional[float] = None
    if total > 0 and ranked_employers:
        top3_total = sum(count for _, count in ranked_employers[:3])
        employer_concentration_top3_pct = round((top3_total / total) * 100.0, 2)

    return DemandMetrics(
        total_relevant_postings=total,
        dated_postings_count=dated_count,
        missing_date_count=missing_date_count,
        date_coverage_pct=date_coverage_pct,
        recent_postings_count=recent_count,
        date_range_days=date_range_days,
        recency_breakdown=recency_breakdown,
        unique_employers_count=len(employer_counts),
        top_employers=top_employers,
        employer_concentration_top3_pct=employer_concentration_top3_pct,
        reference_date_utc=ref_dt.isoformat(),
    )
