"""Convenience entry points for deterministic HireStack market metrics."""

from __future__ import annotations

from app.services.analysis.aggregation import aggregate_market_analysis, deduplicate_batch_results
from app.services.analysis.batching import create_analysis_batches
from app.services.analysis.compensation import (
    annualize_amount,
    calculate_compensation_metrics,
    linear_percentile,
)
from app.services.analysis.confidence import build_insight_candidates, evaluate_confidence
from app.services.analysis.demand import calculate_demand_metrics, normalize_employer_name
from app.services.analysis.hiring_outlook import HiringOutlookThresholds, determine_hiring_outlook
from app.services.analysis.skills import (
    SKILL_ALIAS_MAP,
    aggregate_skills,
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
