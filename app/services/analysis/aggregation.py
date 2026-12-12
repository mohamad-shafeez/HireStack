"""Deterministic aggregation service combining parallel batch results with Python metrics."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from app.core.config import Settings
from app.models.analysis import BatchAnalysisResult, MarketMetrics
from app.models.postings import JobPosting
from app.services.analysis.compensation import calculate_compensation_metrics
from app.services.analysis.confidence import build_insight_candidates, evaluate_confidence
from app.services.analysis.demand import calculate_demand_metrics
from app.services.analysis.hiring_outlook import determine_hiring_outlook
from app.services.analysis.skills import aggregate_skills

_STATUS_PRIORITY = {"completed": 2, "failed": 1}


def deduplicate_batch_results(
    batch_results: list[BatchAnalysisResult],
) -> list[BatchAnalysisResult]:
    """Deduplicate batch results by batch_id and sort deterministically by batch_index."""
    by_id: dict[str, BatchAnalysisResult] = {}
    for res in batch_results:
        existing = by_id.get(res.batch_id)
        if existing is None or _STATUS_PRIORITY.get(res.status, 0) >= _STATUS_PRIORITY.get(
            existing.status, 0
        ):
            by_id[res.batch_id] = res

    return sorted(
        by_id.values(),
        key=lambda item: (item.batch_index, item.batch_id),
    )


def aggregate_market_analysis(
    *,
    postings: list[JobPosting],
    batch_results: list[BatchAnalysisResult],
    date_range_days: int = 30,
    requested_currency: Optional[str] = None,
    reference_date: Optional[datetime] = None,
    settings: Optional[Settings] = None,
) -> MarketMetrics:
    """Deterministically combine parallel skill-extraction batches with Python demand,
    compensation, confidence, and hiring-outlook calculations.

    Guarantees:
    - Every retained posting is counted at most once (deduplicated by ``posting_id``).
    - Identical inputs always produce identical ``MarketMetrics`` outputs.
    - Failed batches are tracked transparently and reflected in coverage and confidence.
    """
    cfg = settings or Settings(_env_file=None)
    ref_dt = reference_date or datetime.now(timezone.utc)
    if ref_dt.tzinfo is None:
        ref_dt = ref_dt.replace(tzinfo=timezone.utc)

    # Deduplicate retained postings by posting_id while preserving deterministic order
    seen_ids: set[str] = set()
    unique_postings: list[JobPosting] = []
    for p in postings:
        if p.posting_id not in seen_ids:
            seen_ids.add(p.posting_id)
            unique_postings.append(p)

    deduped_batches = deduplicate_batch_results(batch_results)
    completed_batches = [b for b in deduped_batches if b.status == "completed"]
    failed_batches = [b for b in deduped_batches if b.status != "completed"]

    # 1. Deterministic demand metrics
    demand = calculate_demand_metrics(
        unique_postings,
        date_range_days=date_range_days,
        reference_date=ref_dt,
    )

    # 2. Deterministic compensation metrics
    compensation = calculate_compensation_metrics(
        unique_postings,
        requested_currency=requested_currency,
        hours_per_work_week=cfg.hours_per_work_week,
        work_weeks_per_year=cfg.work_weeks_per_year,
    )

    # 3. Deterministic skill aggregation across valid retained posting_ids
    def _skill_confidence_resolver(support_count: int, coverage_pct: float) -> str:
        return evaluate_confidence(
            support_count,
            coverage_pct=coverage_pct,
            high_min=cfg.confidence_high_min_postings,
            medium_min=cfg.confidence_medium_min_postings,
            min_coverage_for_high=cfg.confidence_min_coverage_pct,
        ).value

    skills, skill_coverage_pct, skill_warnings = aggregate_skills(
        unique_postings,
        deduped_batches,
        confidence_resolver=_skill_confidence_resolver,
    )

    # 4. Confidence-tagged insight candidates
    insight_candidates = build_insight_candidates(
        demand=demand,
        compensation=compensation,
        skills=skills,
        skill_coverage_pct=skill_coverage_pct,
        all_posting_ids=[p.posting_id for p in unique_postings],
        settings=cfg,
    )

    # 5. Deterministic posting-side hiring outlook
    outlook = determine_hiring_outlook(
        demand=demand,
        compensation=compensation,
        skills=skills,
        skill_coverage_pct=skill_coverage_pct,
    )

    # 6. Collect warnings & honest limitations
    warnings: list[str] = list(skill_warnings)
    limitations: list[str] = []

    if failed_batches:
        failed_ids = ", ".join(b.batch_id for b in failed_batches)
        msg = (
            f"{len(failed_batches)} of {len(deduped_batches)} skill-extraction batch(es) "
            f"failed ({failed_ids}); skill coverage is {skill_coverage_pct:.1f}%."
        )
        warnings.append(msg)
        limitations.append(msg)

    for b in deduped_batches:
        for w in b.warnings:
            if w not in warnings:
                warnings.append(w)

    if len(unique_postings) == 0:
        limitations.append("Zero relevant postings were available for market analysis.")
    else:
        if demand.missing_date_count > 0:
            limitations.append(
                f"{demand.missing_date_count} of {demand.total_relevant_postings} posting(s) "
                "were missing publication dates; recency metrics reflect dated postings only."
            )
        if compensation.valid_comparable_count == 0:
            limitations.append(
                "Comparable employer-disclosed salary statistics could not be computed due to "
                "missing currency, unknown salary period, or predicted-only salary data."
            )

    return MarketMetrics(
        analysis_reference_date=ref_dt.isoformat(),
        total_batches=len(deduped_batches),
        completed_batches=len(completed_batches),
        failed_batches=len(failed_batches),
        skill_extraction_coverage_pct=skill_coverage_pct,
        demand=demand,
        compensation=compensation,
        top_skills=skills,
        insight_candidates=insight_candidates,
        hiring_outlook=outlook.model_dump(mode="json"),
        warnings=warnings,
        limitations=limitations,
    )
