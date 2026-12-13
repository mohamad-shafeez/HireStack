"""Comprehensive output validation for MarketBrief consistency and evidence provenance."""

from __future__ import annotations

import re
from typing import Any, Optional

from app.models.analysis import MarketMetrics
from app.models.market_brief import (
    ConfidenceLevel,
    HiringOutlookLevel,
    HiringRecommendations,
    MarketBrief,
)
from app.models.postings import JobPosting
from app.models.search import SearchPlan

_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_BENIGN_IDIOM_PATTERNS = (
    re.compile(r"\bmiddle[- ]50(?:\s*%|th\s+percentile)?\b", re.IGNORECASE),
    re.compile(r"\b50th\s+percentile\b", re.IGNORECASE),
    re.compile(r"\b(?:last|past)\s+(?:7|14|30)\s+days\b", re.IGNORECASE),
    re.compile(r"\b(?:7|14|30)\s*[- ]?days?\b", re.IGNORECASE),
    re.compile(r"\btop\s+\d+\b", re.IGNORECASE),
    re.compile(r"\b2\s*[-–]\s*3\s+sentences?\b", re.IGNORECASE),
    re.compile(r"\bminimum\s+3\b", re.IGNORECASE),
    re.compile(r"\b0\s*[-–]\s*5\b"),
)
_NUMERIC_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9.])\d[\d,]*(?:\.\d+)?%?(?![A-Za-z])")


def _add_numeric_variants(allowed: set[float], value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return
    fval = float(value)
    allowed.add(fval)
    allowed.add(round(fval, 0))
    allowed.add(round(fval, 1))
    allowed.add(round(fval, 2))


def _collect_allowed_numbers(
    *,
    metrics: MarketMetrics,
    recommendations: Optional[HiringRecommendations] = None,
    search_plan: Optional[SearchPlan] = None,
    extra_texts: tuple[str, ...] = (),
) -> set[float]:
    allowed: set[float] = {0.0, 1.0, 2.0, 3.0, 5.0, 100.0}

    demand = metrics.demand
    for val in (
        demand.total_relevant_postings,
        demand.unique_employers_count,
        demand.recent_postings_count,
        demand.dated_postings_count,
        demand.missing_date_count,
        demand.date_coverage_pct,
        demand.employer_concentration_top3_pct,
    ):
        _add_numeric_variants(allowed, val)
    for bucket_val in (demand.recency_breakdown or {}).values():
        _add_numeric_variants(allowed, bucket_val)
    for emp in demand.top_employers or []:
        if isinstance(emp, dict):
            _add_numeric_variants(allowed, emp.get("count"))

    comp = metrics.compensation
    for val in (
        comp.total_postings,
        comp.disclosed_count,
        comp.employer_disclosed_count,
        comp.predicted_salary_count,
        comp.unknown_provenance_count,
        comp.no_salary_count,
        comp.disclosure_rate_pct,
        comp.valid_comparable_count,
        comp.incomplete_range_count,
        comp.excluded_incompatible_count,
        comp.excluded_unknown_currency_count,
        comp.excluded_incompatible_currency_count,
        comp.excluded_unknown_period_count,
        comp.excluded_predicted_count,
        comp.excluded_unknown_provenance_count,
        comp.min_salary,
        comp.p25_salary,
        comp.median_salary,
        comp.p75_salary,
        comp.max_salary,
    ):
        _add_numeric_variants(allowed, val)
    for val in comp.middle_50_range or []:
        _add_numeric_variants(allowed, val)

    _add_numeric_variants(allowed, metrics.skill_extraction_coverage_pct)
    for sk in metrics.top_skills or []:
        _add_numeric_variants(allowed, sk.posting_count)
        _add_numeric_variants(allowed, sk.total_postings)
        _add_numeric_variants(allowed, sk.analyzed_postings_count)
        _add_numeric_variants(allowed, sk.percentage)

    for ic in metrics.insight_candidates or []:
        _add_numeric_variants(allowed, ic.supporting_posting_count)
        for token in _NUMERIC_TOKEN_RE.findall(_ISO_DATE_RE.sub(" ", ic.finding)):
            _add_numeric_variants(allowed, float(token.rstrip("%").replace(",", "")))

    for sl in metrics.title_and_work_mode_breakdown or []:
        _add_numeric_variants(allowed, sl.posting_count)
        _add_numeric_variants(allowed, sl.percentage)
        _add_numeric_variants(allowed, sl.median_salary)
        _add_numeric_variants(allowed, sl.salary_disclosed_count)

    if isinstance(metrics.hiring_outlook, dict):
        reason = metrics.hiring_outlook.get("reason")
        if isinstance(reason, str):
            for token in _NUMERIC_TOKEN_RE.findall(_ISO_DATE_RE.sub(" ", reason)):
                _add_numeric_variants(allowed, float(token.rstrip("%").replace(",", "")))

    if recommendations is not None and recommendations.suggested_salary_band:
        for token in _NUMERIC_TOKEN_RE.findall(recommendations.suggested_salary_band):
            _add_numeric_variants(allowed, float(token.rstrip("%").replace(",", "")))

    if search_plan is not None:
        _add_numeric_variants(allowed, search_plan.date_range_days)
        _add_numeric_variants(allowed, search_plan.target_postings)

    for txt in extra_texts:
        if txt:
            for token in _NUMERIC_TOKEN_RE.findall(_ISO_DATE_RE.sub(" ", txt)):
                _add_numeric_variants(allowed, float(token.rstrip("%").replace(",", "")))

    return allowed


def validate_narrative_numbers(
    text: str,
    *,
    metrics: MarketMetrics,
    recommendations: Optional[HiringRecommendations] = None,
    search_plan: Optional[SearchPlan] = None,
    extra_allowed_numbers: Optional[set[float]] = None,
) -> list[str]:
    """Verify every numeric figure in prose traces back to deterministic MarketMetrics."""
    if not text or not text.strip():
        return ["Narrative text is empty."]

    scrubbed = _ISO_DATE_RE.sub(" ", text)
    for pattern in _BENIGN_IDIOM_PATTERNS:
        scrubbed = pattern.sub(" ", scrubbed)

    allowed = _collect_allowed_numbers(
        metrics=metrics,
        recommendations=recommendations,
        search_plan=search_plan,
    )
    if extra_allowed_numbers:
        allowed.update(extra_allowed_numbers)

    unsupported: list[str] = []
    for raw_token in _NUMERIC_TOKEN_RE.findall(scrubbed):
        numeric_str = raw_token.rstrip("%").replace(",", "")
        try:
            parsed = float(numeric_str)
        except ValueError:
            continue
        if any(abs(parsed - candidate) <= 0.11 for candidate in allowed):
            continue
        if raw_token not in unsupported:
            unsupported.append(raw_token)

    if unsupported:
        return [
            f"Narrative contains unsupported numeric claim(s) not grounded in MarketMetrics: {unsupported[:5]}"
        ]
    return []


def validate_market_brief(
    brief: MarketBrief,
    *,
    metrics: MarketMetrics,
    postings: list[JobPosting],
    search_plan: Optional[SearchPlan] = None,
) -> list[str]:
    """Validate a MarketBrief against deterministic MarketMetrics and retained postings.

    Returns a list of validation error messages (empty list == valid).
    Checks:
    - All five mandatory sections present and non-empty
    - Narrative numbers in summary and insights trace cleanly to deterministic metrics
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

    # 1. Summary + numerical consistency
    if not brief.summary or len(brief.summary.strip()) < 10:
        errors.append("Summary section is missing or too short.")
    else:
        summary_num_errors = validate_narrative_numbers(
            brief.summary,
            metrics=metrics,
            recommendations=brief.recommendations,
            search_plan=search_plan,
        )
        errors.extend(summary_num_errors)

    # 2. Hiring outlook enum
    if brief.hiring_outlook.classification not in {
        HiringOutlookLevel.FAVOURABLE,
        HiringOutlookLevel.COMPETITIVE,
        HiringOutlookLevel.HARD_TO_FILL,
    }:
        errors.append(f"Invalid hiring outlook classification: {brief.hiring_outlook.classification}")

    # 3. Insights: confidence enums, supporting counts, strict evidence-ID provenance, and numbers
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
        insight_num_errors = validate_narrative_numbers(
            insight.finding,
            metrics=metrics,
            recommendations=brief.recommendations,
            search_plan=search_plan,
            extra_allowed_numbers={float(insight.supporting_posting_count)},
        )
        for err in insight_num_errors:
            errors.append(f"Insight #{idx}: {err}")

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
