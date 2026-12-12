"""Deterministic hiring recommendations builder grounded in MarketMetrics and Feature A."""

from __future__ import annotations

from typing import Optional

from app.models.analysis import MarketMetrics, TitleWorkModeSlice
from app.models.market_brief import HiringRecommendations
from app.models.search import SearchPlan

MIN_SALARY_OBS_FOR_RECOMMENDATION = 3


def format_currency_amount(amount: float, currency: Optional[str]) -> str:
    """Format an annual compensation figure cleanly with its ISO currency code."""
    code = (currency or "").strip().upper()
    formatted = f"{amount:,.0f}"
    return f"{code} {formatted}".strip()


def build_hiring_recommendations(
    *,
    primary_title: str,
    metrics: MarketMetrics,
    search_plan: Optional[SearchPlan] = None,
    breakdown: Optional[list[TitleWorkModeSlice]] = None,
    min_salary_observations: int = MIN_SALARY_OBS_FOR_RECOMMENDATION,
) -> HiringRecommendations:
    """Build deterministic title, salary-band, and top-5 skill recommendations.

    Never invents a salary band when comparable non-predicted salary observations
    are insufficient.
    """
    # 1. Suggested job title grounded in approved role + title-variant evidence
    suggested_title = (search_plan.primary_title if search_plan else primary_title).strip()
    title_rationale = (
        f"Derived from the approved primary title '{suggested_title}'."
    )
    if breakdown:
        title_slices = [
            s
            for s in breakdown
            if s.dimension == "title_variant" and s.label != "Other / Unclassified"
        ]
        if title_slices:
            top_slice = max(title_slices, key=lambda s: (s.posting_count, s.label == suggested_title))
            suggested_title = top_slice.label
            title_rationale = (
                f"'{top_slice.label}' appeared in {top_slice.posting_count} of "
                f"{metrics.demand.total_relevant_postings} relevant postings ({top_slice.percentage:.1f}%)."
            )

    # 2. Suggested salary band from comparable non-predicted observations only
    comp = metrics.compensation
    if (
        comp.valid_comparable_count >= min_salary_observations
        and comp.middle_50_range is not None
        and len(comp.middle_50_range) == 2
        and comp.reporting_currency
    ):
        low_str = format_currency_amount(comp.middle_50_range[0], comp.reporting_currency)
        high_str = format_currency_amount(comp.middle_50_range[1], comp.reporting_currency)
        suggested_salary_band = f"{low_str} – {high_str} annual (middle 50%)"
        salary_band_available = True
        salary_band_note = (
            f"Based on {comp.valid_comparable_count} comparable non-predicted annual salary "
            f"observations in {comp.reporting_currency}."
        )
    else:
        suggested_salary_band = "Unavailable — insufficient comparable non-predicted salary data"
        salary_band_available = False
        if comp.valid_comparable_count == 0:
            salary_band_note = (
                "No comparable non-predicted salary observations with known currency and period "
                "were present in the collected postings; salary band cannot be recommended."
            )
        else:
            salary_band_note = (
                f"Only {comp.valid_comparable_count} comparable non-predicted salary observation(s) "
                f"found (minimum {min_salary_observations} required to recommend a market band)."
            )

    # 3. Top 5 skills ordered strictly by actual posting frequency
    recommended_skills = [s.skill for s in metrics.top_skills[:5]]

    return HiringRecommendations(
        suggested_job_title=suggested_title,
        suggested_salary_band=suggested_salary_band,
        recommended_skills=recommended_skills,
        salary_band_available=salary_band_available,
        salary_band_note=salary_band_note,
        title_rationale=title_rationale,
    )
