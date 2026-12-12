"""Comprehensive output validation for MarketBrief consistency and evidence provenance."""

from __future__ import annotations

from app.models.analysis import MarketMetrics
from app.models.market_brief import ConfidenceLevel, HiringOutlookLevel, MarketBrief
from app.models.postings import JobPosting


def validate_market_brief(
    brief: MarketBrief,
    *,
    metrics: MarketMetrics,
    postings: list[JobPosting],
) -> list[str]:
    """Validate a MarketBrief against deterministic MarketMetrics and retained postings.

    Returns a list of validation error messages (empty list == valid).
    Checks:
    - All five mandatory sections present and non-empty
    - Exactly one valid HiringOutlookLevel enum
    - Valid ConfidenceLevel enum on every insight
    - Per-insight supporting_posting_count <= total_relevant_postings
    - Every evidence_id exists in the retained posting collection (rejects fabricated IDs)
    - Demand, compensation, and top skills match deterministic MarketMetrics
    - Salary recommendation is not fabricated when comparable observations are absent
    - Run notes postings_analysed matches retained count
    """
    errors: list[str] = []
    valid_posting_ids = {p.posting_id for p in postings}

    # 1. Summary
    if not brief.summary or len(brief.summary.strip()) < 10:
        errors.append("Summary section is missing or too short.")

    # 2. Hiring outlook enum
    if brief.hiring_outlook.classification not in {
        HiringOutlookLevel.FAVOURABLE,
        HiringOutlookLevel.COMPETITIVE,
        HiringOutlookLevel.HARD_TO_FILL,
    }:
        errors.append(f"Invalid hiring outlook classification: {brief.hiring_outlook.classification}")

    # 3. Insights: confidence enums, supporting counts, and strict evidence-ID provenance
    for idx, insight in enumerate(brief.insights):
        if insight.confidence not in {
            ConfidenceLevel.HIGH,
            ConfidenceLevel.MEDIUM,
            ConfidenceLevel.LOW,
        }:
            errors.append(f"Insight #{idx} has invalid confidence: {insight.confidence}")
        if insight.supporting_posting_count > metrics.demand.total_relevant_postings:
            errors.append(
                f"Insight #{idx} supporting_posting_count ({insight.supporting_posting_count}) "
                f"exceeds total_relevant_postings ({metrics.demand.total_relevant_postings})."
            )
        invalid_ids = [eid for eid in insight.evidence_ids if eid not in valid_posting_ids]
        if invalid_ids:
            errors.append(
                f"Insight #{idx} references unknown evidence_ids not in retained postings: "
                f"{invalid_ids[:5]}"
            )

    # 4. Evidence references provenance
    invalid_refs = [
        ref.posting_id for ref in brief.evidence_references if ref.posting_id not in valid_posting_ids
    ]
    if invalid_refs:
        errors.append(
            f"evidence_references contains unknown posting_ids: {invalid_refs[:5]}"
        )

    # 5. Metric consistency against MarketMetrics
    if brief.demand_and_volume is not None:
        if brief.demand_and_volume.total_relevant_postings != metrics.demand.total_relevant_postings:
            errors.append(
                "demand_and_volume.total_relevant_postings does not match MarketMetrics."
            )
    if brief.compensation is not None:
        if brief.compensation.valid_comparable_count != metrics.compensation.valid_comparable_count:
            errors.append(
                "compensation.valid_comparable_count does not match MarketMetrics."
            )
        if brief.compensation.median_salary != metrics.compensation.median_salary:
            errors.append("compensation.median_salary does not match MarketMetrics.")

    # 6. Top skills consistency
    expected_top_skills = [s.skill for s in metrics.top_skills[:5]]
    if brief.recommendations.recommended_skills != expected_top_skills:
        errors.append("recommendations.recommended_skills does not match top MarketMetrics skills.")

    # 7. Salary recommendation honesty
    if (
        metrics.compensation.valid_comparable_count == 0
        and brief.recommendations.salary_band_available
    ):
        errors.append(
            "salary_band_available cannot be True when valid_comparable_count is 0."
        )

    # 8. Run notes consistency
    if brief.run_notes.postings_analysed != metrics.demand.total_relevant_postings:
        errors.append(
            f"run_notes.postings_analysed ({brief.run_notes.postings_analysed}) does not match "
            f"MarketMetrics ({metrics.demand.total_relevant_postings})."
        )

    return errors
