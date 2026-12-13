"""Structured MarketBrief synthesis with bounded retry, optional fallback model, and safe deterministic fallback."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from app.core.config import Settings
from app.models.analysis import EvidenceReference, MarketMetrics, TitleWorkModeSlice
from app.models.market_brief import (
    BriefNarrativeDraft,
    ConfidenceLevel,
    HiringOutlook,
    HiringOutlookLevel,
    HiringRecommendations,
    JobDescriptionOutput,
    MarketBrief,
    MarketInsight,
    RunNotes,
)
from app.models.postings import JobPosting
from app.models.requests import HiringRequest
from app.models.search import SearchPlan
from app.services.llm.factory import ScoutLLMClient
from app.services.reporting.recommendations import build_hiring_recommendations
from app.services.reporting.validation import (
    validate_market_brief,
    validate_narrative_numbers,
)

logger = logging.getLogger("talent_market_scout.services.reporting.brief_generator")


_LOW_SKILL_SNIPPET_LIMITATION = (
    "Skill coverage and counts are limited because Adzuna payloads contain "
    "snippet-length descriptions rather than full job descriptions."
)


def _has_low_skill_signal(metrics: MarketMetrics) -> bool:
    if metrics.demand.total_relevant_postings <= 0:
        return False
    top_skill_pct = max((sf.percentage for sf in metrics.top_skills), default=0.0)
    return (
        metrics.skill_extraction_coverage_pct < 80.0
        or not metrics.top_skills
        or top_skill_pct < 25.0
    )


def _build_deterministic_summary(
    *,
    request: HiringRequest,
    metrics: MarketMetrics,
    recommendations: HiringRecommendations,
    outlook: HiringOutlook,
) -> str:
    """Build an accurate, deterministic 2-3 sentence market summary from MarketMetrics."""
    total = metrics.demand.total_relevant_postings
    employers = metrics.demand.unique_employers_count
    role = recommendations.suggested_job_title
    location = request.location

    if total == 0:
        return (
            f"No relevant job postings were found for {role} in {location} within the configured "
            f"search window. Because the sample is empty, compensation and skill benchmarks are "
            f"unavailable and the posting-side hiring outlook ({outlook.classification.value}) "
            f"carries low evidence."
        )

    s1 = (
        f"Across {total} relevant job postings from {employers} unique employer(s) for "
        f"{role} in {location}, the posting-side hiring outlook is {outlook.classification.value}."
    )
    obs_count = metrics.compensation.valid_comparable_count
    obs_word = "observation" if obs_count == 1 else "observations"
    if recommendations.salary_band_available and obs_count >= 3:
        s2 = (
            f"Comparable non-predicted pay data ({obs_count} "
            f"{obs_word}, {metrics.compensation.disclosure_rate_pct:.1f}% non-predicted rate) "
            f"points to a middle-50% band of {recommendations.suggested_salary_band}."
        )
    else:
        s2 = (
            f"Insufficient comparable data (< 3 non-predicted observations): "
            f"{obs_count} comparable {obs_word} found "
            f"({metrics.compensation.disclosure_rate_pct:.1f}% non-predicted rate), so median "
            f"and salary band benchmarks are withheld."
        )
    if recommendations.recommended_skills:
        s3 = (
            f"The most frequently requested skills are "
            f"{', '.join(recommendations.recommended_skills[:5])}."
        )
        if _has_low_skill_signal(metrics):
            s3 += (
                " Note that skill counts reflect Adzuna snippet-length descriptions rather than "
                "full job descriptions."
            )
        return f"{s1} {s2} {s3}"
    if _has_low_skill_signal(metrics):
        return (
            f"{s1} {s2} Skill extraction yielded no recurring skills from the available "
            f"Adzuna snippet-length descriptions."
        )
    return f"{s1} {s2}"


def _build_evidence_references(
    postings: list[JobPosting],
    referenced_ids: set[str],
    max_refs: int = 500,
) -> list[EvidenceReference]:
    """Build traceable EvidenceReference objects strictly from retained postings."""
    by_id = {p.posting_id: p for p in postings}
    refs: list[EvidenceReference] = []
    ordered_ids = [pid for pid in [p.posting_id for p in postings] if pid in referenced_ids]
    if not ordered_ids:
        ordered_ids = [p.posting_id for p in postings[:max_refs]]

    for pid in ordered_ids[:max_refs]:
        p = by_id.get(pid)
        if p is None:
            continue
        refs.append(
            EvidenceReference(
                posting_id=p.posting_id,
                title=p.title,
                company=p.company,
                location=p.location,
                original_url=p.original_url,
                source=p.source,
            )
        )
    return refs


def _build_insights(
    metrics: MarketMetrics,
    valid_posting_ids: set[str],
    narrative_draft: Optional[BriefNarrativeDraft] = None,
    *,
    recommendations: Optional[HiringRecommendations] = None,
    search_plan: Optional[SearchPlan] = None,
    warnings: Optional[list[str]] = None,
) -> list[MarketInsight]:
    """Convert InsightCandidates into validated MarketInsights with strict evidence filtering."""
    insights: list[MarketInsight] = []
    wordings = narrative_draft.insight_wordings if narrative_draft else []
    for idx, cand in enumerate(metrics.insight_candidates):
        try:
            conf = ConfidenceLevel(cand.confidence)
        except ValueError:
            conf = ConfidenceLevel.LOW

        filtered_ids = [eid for eid in cand.evidence_ids if eid in valid_posting_ids]
        # Never present a <3 posting salary median as a headline market insight
        if cand.category == "compensation" and metrics.compensation.valid_comparable_count < 3:
            comp_count = metrics.compensation.valid_comparable_count
            obs_word = "observation" if comp_count == 1 else "observations"
            finding_text = (
                f"Insufficient comparable data (< 3 non-predicted observations): "
                f"{comp_count} comparable {obs_word} found "
                f"({metrics.compensation.disclosure_rate_pct:.1f}% non-predicted rate); "
                f"median and middle-50% salary benchmarks are withheld."
            )
        else:
            # Accept polished LLM wording only if non-empty AND all numbers trace cleanly to MarketMetrics
            finding_text = cand.finding
            if idx < len(wordings) and isinstance(wordings[idx], str) and len(wordings[idx].strip()) >= 10:
                candidate_wording = wordings[idx].strip()
                num_errors = validate_narrative_numbers(
                    candidate_wording,
                    metrics=metrics,
                    recommendations=recommendations,
                    search_plan=search_plan,
                    extra_allowed_numbers={float(cand.supporting_posting_count)},
                )
                if not num_errors:
                    finding_text = candidate_wording
                elif warnings is not None:
                    warnings.append(
                        f"Retained deterministic insight #{idx + 1} wording because LLM wording introduced unverified numbers."
                    )

        insights.append(
            MarketInsight(
                finding=finding_text,
                confidence=conf,
                supporting_posting_count=cand.supporting_posting_count,
                evidence_ids=filtered_ids,
                basis=cand.basis,
                limitations=list(cand.limitations),
            )
        )
    return insights


def _build_run_notes(
    *,
    request: HiringRequest,
    metrics: MarketMetrics,
    search_plan: Optional[SearchPlan],
    clarification_questions: list[str],
    clarification_answers: list[str],
    search_limitations: list[str],
    failed_batch_ids: list[str],
    effective_currency: Optional[str],
    currency_loaded_from_store: bool,
) -> RunNotes:
    """Assemble RunNotes strictly from actual AgentState and MarketMetrics."""
    plan_assumptions: list[str] = []
    if search_plan is not None:
        plan_assumptions.append(
            f"Approved search plan: primary='{search_plan.primary_title}', "
            f"location='{search_plan.location}', window={search_plan.date_range_days} days, "
            f"target={search_plan.target_postings} postings."
        )
        if search_plan.alternative_titles:
            plan_assumptions.append(
                f"Alternative titles searched: {', '.join(search_plan.alternative_titles)}."
            )
    if effective_currency:
        source_note = "loaded from LangGraph Store preferences" if currency_loaded_from_store else "specified in request"
        plan_assumptions.append(f"Preferred reporting currency: {effective_currency} ({source_note}).")

    assumptions = list(metrics.compensation.assumptions)
    assumptions.append(
        "Hiring outlook uses a deterministic posting-side pressure score (volume, unique employers, "
        "and skills appearing in >= 40% of postings); it does not measure candidate supply."
    )

    limitations = list(metrics.limitations)
    for note in metrics.compensation.normalization_notes:
        if note not in limitations:
            limitations.append(note)
    if _has_low_skill_signal(metrics) and _LOW_SKILL_SNIPPET_LIMITATION not in limitations:
        limitations.append(_LOW_SKILL_SNIPPET_LIMITATION)

    return RunNotes(
        original_request_summary=f"{request.role} — {request.location}",
        questions_asked=list(clarification_questions),
        answers_received=list(clarification_answers),
        postings_analysed=metrics.demand.total_relevant_postings,
        analysis_coverage_pct=metrics.skill_extraction_coverage_pct,
        search_plan_assumptions=plan_assumptions,
        search_limitations=list(search_limitations),
        failed_batches=list(failed_batch_ids),
        assumptions=assumptions,
        limitations=limitations,
    )


def generate_validated_market_brief(
    *,
    run_id: str,
    request: HiringRequest,
    metrics: MarketMetrics,
    postings: list[JobPosting],
    search_plan: Optional[SearchPlan] = None,
    breakdown: Optional[list[TitleWorkModeSlice]] = None,
    job_description: Optional[JobDescriptionOutput] = None,
    clarification_questions: Optional[list[str]] = None,
    clarification_answers: Optional[list[str]] = None,
    search_limitations: Optional[list[str]] = None,
    failed_batch_ids: Optional[list[str]] = None,
    effective_currency: Optional[str] = None,
    currency_loaded_from_store: bool = False,
    llm_client: Optional[ScoutLLMClient] = None,
    settings: Optional[Settings] = None,
) -> tuple[MarketBrief, list[str]]:
    """Generate and validate a final MarketBrief with bounded retry and fallback.

    Returns ``(market_brief, warnings)``.
    """
    cfg = settings or Settings(_env_file=None)
    warnings: list[str] = []
    valid_posting_ids = {p.posting_id for p in postings}

    # 1. Deterministic recommendations & outlook
    recommendations = build_hiring_recommendations(
        primary_title=request.role,
        metrics=metrics,
        search_plan=search_plan,
        breakdown=breakdown,
    )
    if metrics.hiring_outlook:
        outlook = HiringOutlook.model_validate(metrics.hiring_outlook)
    else:
        outlook = HiringOutlook(
            classification=HiringOutlookLevel.FAVOURABLE,
            reason=(
                "Insufficient posting volume to establish strong employer demand; "
                "job ads measure posting demand rather than candidate supply."
            ),
        )

    run_notes = _build_run_notes(
        request=request,
        metrics=metrics,
        search_plan=search_plan,
        clarification_questions=clarification_questions or [],
        clarification_answers=clarification_answers or [],
        search_limitations=search_limitations or [],
        failed_batch_ids=failed_batch_ids or [],
        effective_currency=effective_currency,
        currency_loaded_from_store=currency_loaded_from_store,
    )

    # 2. Attempt structured LLM narrative wording with bounded corrective retries + optional fallback
    narrative: Optional[BriefNarrativeDraft] = None
    generation_mechanism = "deterministic_fallback"
    max_retries = cfg.brief_generation_max_retries
    last_error: Optional[str] = None

    if llm_client is not None:
        for attempt in range(max_retries + 1):
            try:
                draft = llm_client.generate_brief_narrative(
                    request=request,
                    metrics=metrics,
                    recommendations=recommendations,
                    corrective_error=last_error,
                    use_fallback=False,
                )
                validated_draft = BriefNarrativeDraft.model_validate(draft)
                summary_errors = validate_narrative_numbers(
                    validated_draft.summary,
                    metrics=metrics,
                    recommendations=recommendations,
                    search_plan=search_plan,
                )
                if summary_errors:
                    raise ValueError("; ".join(summary_errors))
                narrative = validated_draft
                generation_mechanism = (
                    "primary_llm" if attempt == 0 else "primary_llm_after_retry"
                )
                break
            except Exception as exc:
                last_error = f"Validation or generation error on attempt {attempt + 1}: {exc}"
                logger.warning(
                    "Brief narrative generation failed on primary model (attempt %d/%d): %s",
                    attempt + 1,
                    max_retries + 1,
                    exc,
                )

        # Optional fallback model if primary exhausted all retries
        has_fallback = bool(cfg.llm_fallback_model) or bool(
            getattr(llm_client, "fallback_available", False)
        )
        if narrative is None and has_fallback:
            try:
                draft = llm_client.generate_brief_narrative(
                    request=request,
                    metrics=metrics,
                    recommendations=recommendations,
                    corrective_error=last_error,
                    use_fallback=True,
                )
                validated_fb = BriefNarrativeDraft.model_validate(draft)
                fb_errors = validate_narrative_numbers(
                    validated_fb.summary,
                    metrics=metrics,
                    recommendations=recommendations,
                    search_plan=search_plan,
                )
                if fb_errors:
                    raise ValueError("; ".join(fb_errors))
                narrative = validated_fb
                generation_mechanism = "fallback_llm"
                warnings.append(
                    "Primary LLM failed structured brief generation; succeeded using configured fallback model."
                )
            except Exception as exc:
                logger.warning("Fallback LLM brief generation also failed: %s", exc)
                warnings.append(
                    "Both primary and fallback LLMs failed structured brief synthesis; "
                    "generated deterministic Python fallback brief."
                )
        elif narrative is None:
            warnings.append(
                "Primary LLM failed structured brief synthesis after bounded retries; "
                "generated deterministic Python fallback brief."
            )

    summary_text = (
        narrative.summary.strip()
        if narrative is not None
        else _build_deterministic_summary(
            request=request,
            metrics=metrics,
            recommendations=recommendations,
            outlook=outlook,
        )
    )

    insights = _build_insights(
        metrics,
        valid_posting_ids,
        narrative_draft=narrative,
        recommendations=recommendations,
        search_plan=search_plan,
        warnings=warnings,
    )
    all_referenced_ids: set[str] = set()
    for ins in insights:
        all_referenced_ids.update(ins.evidence_ids)
    evidence_refs = _build_evidence_references(postings, all_referenced_ids)

    has_limitations = bool(
        metrics.limitations
        or (search_limitations or [])
        or (failed_batch_ids or [])
        or metrics.demand.total_relevant_postings == 0
    )
    if generation_mechanism in {"fallback_llm", "deterministic_fallback"}:
        report_status = "generated_with_fallback"
    elif has_limitations:
        report_status = "generated_with_limitations"
    else:
        report_status = "generated"

    brief = MarketBrief(
        run_id=run_id,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        report_status=report_status,
        generation_mechanism=generation_mechanism,
        request=request,
        summary=summary_text,
        demand_and_volume=metrics.demand,
        compensation=metrics.compensation,
        skills=metrics.top_skills,
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=outlook,
        run_notes=run_notes,
        title_and_work_mode_breakdown=list(breakdown or []),
        job_description=job_description,
        evidence_references=evidence_refs,
    )

    validation_errors = validate_market_brief(
        brief,
        metrics=metrics,
        postings=postings,
        search_plan=search_plan,
    )
    if validation_errors:
        logger.error("MarketBrief consistency validation failed: %s", validation_errors)
        warnings.extend(validation_errors)
        brief = brief.model_copy(update={"report_status": "failed"})

    return brief, warnings
