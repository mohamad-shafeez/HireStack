"""Market intelligence and parallel batch analysis services for HireStack (Batch 4)."""

from app.services.analysis.metrics import (
    HiringOutlookThresholds,
    SKILL_ALIAS_MAP,
    aggregate_market_analysis,
    aggregate_skills,
    annualize_amount,
    build_insight_candidates,
    calculate_compensation_metrics,
    calculate_demand_metrics,
    create_analysis_batches,
    deduplicate_batch_results,
    determine_hiring_outlook,
    evaluate_confidence,
    linear_percentile,
    normalize_employer_name,
    normalize_skill_name,
)

__all__ = [
    "HiringOutlookThresholds",
    "SKILL_ALIAS_MAP",
    "aggregate_market_analysis",
    "aggregate_skills",
    "annualize_amount",
    "build_insight_candidates",
    "calculate_compensation_metrics",
    "calculate_demand_metrics",
    "create_analysis_batches",
    "deduplicate_batch_results",
    "determine_hiring_outlook",
    "evaluate_confidence",
    "linear_percentile",
    "normalize_employer_name",
    "normalize_skill_name",
]
