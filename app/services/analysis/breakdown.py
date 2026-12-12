"""Feature A: Deterministic Title-Variant & Work-Mode Breakdown (zero API/LLM calls).

Operates strictly on already-collected JobPosting records and reuses
``calculate_compensation_metrics`` so salary medians obey the exact same
provenance, single-currency, known-period, and complete-range rules as the main
compensation engine.
"""

from __future__ import annotations

import re
from typing import Optional

from app.models.analysis import TitleWorkModeSlice
from app.models.postings import JobPosting
from app.models.search import SearchPlan
from app.services.analysis.compensation import calculate_compensation_metrics

_WORK_MODE_LABELS = ("On-site", "Hybrid", "Remote", "Unknown / Not specified")


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def classify_title_variant(
    posting_title: str,
    candidate_titles: list[str],
) -> str:
    """Assign a posting to at most one approved title variant, or 'Other / Unclassified'.

    Uses conservative normalized matching:
    1. Exact normalized title match.
    2. Substring match of the longest matching variant (so 'Business Data Analyst'
       matches before shorter 'Data Analyst').
    3. Otherwise returns 'Other / Unclassified' (never forces an uncertain match).
    """
    norm_posting = _normalize_text(posting_title)
    if not norm_posting or not candidate_titles:
        return "Other / Unclassified"

    ordered = sorted(
        [(t, _normalize_text(t)) for t in candidate_titles if t and t.strip()],
        key=lambda item: len(item[1]),
        reverse=True,
    )

    for original, norm_variant in ordered:
        if norm_posting == norm_variant:
            return original

    for original, norm_variant in ordered:
        if norm_variant and re.search(rf"\b{re.escape(norm_variant)}\b", norm_posting):
            return original

    return "Other / Unclassified"


def classify_work_mode(posting: JobPosting) -> str:
    """Classify a posting's work arrangement without guessing missing data."""
    raw = (posting.work_mode or "").strip().lower()
    if raw:
        if "hybrid" in raw:
            return "Hybrid"
        if "remote" in raw or "work from home" in raw or "wfh" in raw:
            return "Remote"
        if "on-site" in raw or "onsite" in raw or "in-office" in raw or "office" in raw:
            return "On-site"
    return "Unknown / Not specified"


def _build_slices_for_groups(
    *,
    dimension: str,
    groups: dict[str, list[JobPosting]],
    total_postings: int,
    requested_currency: Optional[str],
    hours_per_work_week: float,
    work_weeks_per_year: float,
    fixed_order: Optional[list[str]] = None,
) -> list[TitleWorkModeSlice]:
    """Compute posting counts, percentages, and normalized salary medians per group."""
    slices: list[TitleWorkModeSlice] = []
    if fixed_order is not None:
        labels = [lbl for lbl in fixed_order if lbl in groups and groups[lbl]]
    else:
        labels = sorted(
            [lbl for lbl, items in groups.items() if items],
            key=lambda lbl: (lbl == "Other / Unclassified", -len(groups[lbl]), lbl.lower()),
        )

    for label in labels:
        items = groups[label]
        comp = calculate_compensation_metrics(
            items,
            requested_currency=requested_currency,
            hours_per_work_week=hours_per_work_week,
            work_weeks_per_year=work_weeks_per_year,
        )
        pct = round((len(items) / total_postings) * 100.0, 2) if total_postings > 0 else 0.0
        slices.append(
            TitleWorkModeSlice(
                dimension=dimension,
                label=label,
                posting_count=len(items),
                percentage=pct,
                median_salary=comp.median_salary,
                reporting_currency=comp.reporting_currency,
                salary_disclosed_count=comp.valid_comparable_count,
                evidence_ids=[p.posting_id for p in items],
            )
        )
    return slices


def compute_title_and_work_mode_breakdown(
    postings: list[JobPosting],
    search_plan: Optional[SearchPlan] = None,
    *,
    requested_currency: Optional[str] = None,
    hours_per_work_week: float = 40.0,
    work_weeks_per_year: float = 52.0,
) -> list[TitleWorkModeSlice]:
    """Compute Feature A title-variant and work-mode breakdowns purely in Python.

    Guarantees:
    - Zero external API calls and zero LLM calls.
    - Every unique posting is counted at most once in title_variant and at most once in work_mode.
    - Identical inputs always yield identical output ordering and figures.
    """
    seen: set[str] = set()
    unique_postings: list[JobPosting] = []
    for p in postings:
        if p.posting_id not in seen:
            seen.add(p.posting_id)
            unique_postings.append(p)

    total = len(unique_postings)
    if total == 0:
        return []

    candidate_titles: list[str] = []
    if search_plan is not None:
        candidate_titles = [search_plan.primary_title, *search_plan.alternative_titles]

    title_groups: dict[str, list[JobPosting]] = {}
    work_mode_groups: dict[str, list[JobPosting]] = {lbl: [] for lbl in _WORK_MODE_LABELS}

    for posting in unique_postings:
        variant = classify_title_variant(posting.title, candidate_titles)
        title_groups.setdefault(variant, []).append(posting)

        mode = classify_work_mode(posting)
        work_mode_groups[mode].append(posting)

    title_slices = _build_slices_for_groups(
        dimension="title_variant",
        groups=title_groups,
        total_postings=total,
        requested_currency=requested_currency,
        hours_per_work_week=hours_per_work_week,
        work_weeks_per_year=work_weeks_per_year,
    )
    mode_slices = _build_slices_for_groups(
        dimension="work_mode",
        groups=work_mode_groups,
        total_postings=total,
        requested_currency=requested_currency,
        hours_per_work_week=hours_per_work_week,
        work_weeks_per_year=work_weeks_per_year,
        fixed_order=list(_WORK_MODE_LABELS),
    )
    return [*title_slices, *mode_slices]
