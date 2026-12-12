"""Centralized confidence engine for HireStack market intelligence insights.

Default project thresholds (configurable via Settings):
- High:   >= 30 supporting postings AND >= 80% analysis coverage AND no severe quality degradation.
- Medium: 10-29 supporting postings (or >= 30 downgraded due to incomplete coverage/quality).
- Low:    < 10 supporting postings.

Crucially, every insight uses its OWN supporting observation count (e.g., compensation
uses valid_comparable_count; each skill uses that skill's posting_count) rather than the
overall dataset size.
"""

from __future__ import annotations

from typing import Optional

from app.core.config import Settings
from app.models.analysis import (
    CompensationMetrics,
    DemandMetrics,
    InsightCandidate,
    SkillFrequency,
)
from app.models.market_brief import ConfidenceLevel


def evaluate_confidence(
    supporting_count: int,
    *,
    coverage_pct: float = 100.0,
    degraded_quality: bool = False,
    high_min: int = 30,
    medium_min: int = 10,
    min_coverage_for_high: float = 80.0,
) -> ConfidenceLevel:
    """Compute a deterministic ConfidenceLevel from support count and data quality."""
    if supporting_count < medium_min:
        return ConfidenceLevel.LOW

    if (
        supporting_count >= high_min
        and coverage_pct >= min_coverage_for_high
        and not degraded_quality
    ):
        return ConfidenceLevel.HIGH

    return ConfidenceLevel.MEDIUM


def build_insight_candidates(
    *,
    demand: DemandMetrics,
    compensation: CompensationMetrics,
    skills: list[SkillFrequency],
    skill_coverage_pct: float,
    all_posting_ids: list[str],
    settings: Optional[Settings] = None,
) -> list[InsightCandidate]:
    """Generate structured, confidence-tagged insight candidates from deterministic metrics."""
    high_min = settings.confidence_high_min_postings if settings else 30
    medium_min = settings.confidence_medium_min_postings if settings else 10
    min_cov = settings.confidence_min_coverage_pct if settings else 80.0

    insights: list[InsightCandidate] = []

    # 1. Demand & Volume insight
    demand_limitations: list[str] = []
    if demand.missing_date_count > 0:
        demand_limitations.append(
            f"{demand.missing_date_count} of {demand.total_relevant_postings} postings lacked a posting timestamp."
        )
    if demand.total_relevant_postings == 0:
        demand_limitations.append("No relevant postings were collected.")

    demand_conf = evaluate_confidence(
        demand.total_relevant_postings,
        coverage_pct=demand.date_coverage_pct if demand.total_relevant_postings > 0 else 0.0,
        degraded_quality=(demand.total_relevant_postings == 0),
        high_min=high_min,
        medium_min=medium_min,
        min_coverage_for_high=min_cov,
    )
    top_emp_text = (
        f" Top hiring employer: {demand.top_employers[0]['company']} "
        f"({demand.top_employers[0]['posting_count']} postings)."
        if demand.top_employers
        else ""
    )
    insights.append(
        InsightCandidate(
            category="demand",
            finding=(
                f"Collected {demand.total_relevant_postings} relevant postings across "
                f"{demand.unique_employers_count} unique employers ({demand.recent_postings_count} "
                f"posted within the last 7 days).{top_emp_text}"
            ),
            confidence=demand_conf.value,
            supporting_posting_count=demand.total_relevant_postings,
            evidence_ids=list(all_posting_ids),
            basis="Deterministic count over deduplicated, relevance-filtered postings.",
            limitations=demand_limitations,
        )
    )

    # 2. Compensation insight (uses valid_comparable_count ONLY, never total postings)
    comp_conf = evaluate_confidence(
        compensation.valid_comparable_count,
        coverage_pct=100.0 if compensation.valid_comparable_count > 0 else 0.0,
        degraded_quality=(compensation.valid_comparable_count == 0),
        high_min=high_min,
        medium_min=medium_min,
        min_coverage_for_high=min_cov,
    )
    if compensation.valid_comparable_count > 0 and compensation.median_salary is not None:
        curr = compensation.reporting_currency or "unspecified currency"
        comp_finding = (
            f"Annual employer-disclosed median salary is {curr} {compensation.median_salary:,.0f} "
            f"(middle 50%: {curr} {compensation.p25_salary:,.0f}–{compensation.p75_salary:,.0f}), "
            f"based on {compensation.valid_comparable_count} comparable postings "
            f"({compensation.disclosure_rate_pct:.1f}% employer disclosure rate)."
        )
    else:
        comp_finding = (
            f"Comparable annual salary statistics could not be computed "
            f"(0 comparable employer-disclosed postings; employer disclosure rate: "
            f"{compensation.disclosure_rate_pct:.1f}%)."
        )

    insights.append(
        InsightCandidate(
            category="compensation",
            finding=comp_finding,
            confidence=comp_conf.value,
            supporting_posting_count=compensation.valid_comparable_count,
            evidence_ids=list(compensation.evidence_ids),
            basis=(
                "Employer-disclosed, single-currency, known-period complete salary ranges "
                "normalized to annual midpoints."
            ),
            limitations=list(compensation.normalization_notes),
        )
    )

    # 3. Top Skills insights (up to top 5 skills, each using its own posting_count)
    skill_lims: list[str] = []
    if skill_coverage_pct < 100.0:
        skill_lims.append(
            f"Skill extraction covered {skill_coverage_pct:.1f}% of retained postings."
        )
    skill_lims.append(
        "Adzuna job payloads contain description snippets rather than guaranteed full job descriptions."
    )

    for sf in skills[:5]:
        sf_conf = evaluate_confidence(
            sf.posting_count,
            coverage_pct=skill_coverage_pct,
            degraded_quality=(skill_coverage_pct < min_cov),
            high_min=high_min,
            medium_min=medium_min,
            min_coverage_for_high=min_cov,
        )
        insights.append(
            InsightCandidate(
                category="skills",
                finding=(
                    f"{sf.skill} appears in {sf.posting_count} of {sf.total_postings} "
                    f"relevant postings ({sf.percentage:.1f}%)."
                ),
                confidence=sf_conf.value,
                supporting_posting_count=sf.posting_count,
                evidence_ids=list(sf.evidence_ids),
                basis="LLM structured extraction per batch with centralized alias normalization and once-per-posting counting.",
                limitations=list(skill_lims),
            )
        )

    return insights
