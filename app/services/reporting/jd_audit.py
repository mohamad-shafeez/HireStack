"""Feature B: Client-Ready Job Ad Lead (Mode 1) & Existing JD Market-Gap Audit (Mode 2)."""

from __future__ import annotations

import logging
import re
from typing import Optional

from app.models.analysis import MarketMetrics, TitleWorkModeSlice
from app.models.market_brief import (
    HiringRecommendations,
    JDExtractionResult,
    JobAdLead,
    JobDescriptionAudit,
    JobDescriptionOutput,
    SalaryTransparencyAudit,
    SkillAuditItem,
)
from app.models.requests import HiringRequest
from app.services.analysis.skills import normalize_skill_name
from app.services.llm.factory import ScoutLLMClient

logger = logging.getLogger("talent_market_scout.services.reporting.jd_audit")

# Conservative currency/compensation pattern used as a deterministic fallback/validator
# when inspecting whether an existing JD contains a real salary statement (never matches
# years of experience, phone numbers, or numeric job IDs).
_COMPENSATION_REGEX = re.compile(
    r"(?i)(?:salary|compensation|pay\s*range|ctc|package|base\s*pay)\s*[:\-]?\s*"
    r"(?:₹|rs\.?|inr|usd|\$|eur|€|gbp|£)?\s*\d[\d,\.]*\s*(?:k|l|lpa|lakhs?|crore|per\s*(?:year|annum|month|hour)|/yr|/hr)?"
    r"|(?:₹|rs\.?|inr|usd|\$|eur|€|gbp|£)\s*\d[\d,\.]{2,}\s*(?:k|l|lpa|lakhs?)?\s*(?:-|to|–)\s*(?:₹|rs\.?|inr|usd|\$|eur|€|gbp|£)?\s*\d[\d,\.]{2,}",
)


def _deterministic_jd_fallback_extract(existing_jd: str) -> JDExtractionResult:
    """Safe fallback extractor if structured LLM JD extraction fails."""
    match = _COMPENSATION_REGEX.search(existing_jd)
    summary = " ".join(existing_jd.strip().split())[:240]
    if len(summary) < 5:
        summary = "Existing job description provided by user."
    return JDExtractionResult(
        extracted_skills=[],
        weakly_mentioned_skills=[],
        has_compensation_statement=bool(match),
        detected_compensation_text=match.group(0).strip() if match else None,
        jd_summary=summary,
    )


def generate_job_ad_lead(
    *,
    request: HiringRequest,
    metrics: MarketMetrics,
    recommendations: HiringRecommendations,
    breakdown: Optional[list[TitleWorkModeSlice]] = None,
) -> JobAdLead:
    """Mode 1 (No existing JD): Generate a copy-paste-ready, evidence-grounded Job Ad Lead.

    Never invents company benefits, years of experience, company culture, or unsupported pay.
    """
    top_skills = recommendations.recommended_skills[:5]
    total = metrics.demand.total_relevant_postings
    location = request.location

    if top_skills:
        skills_phrase = ", ".join(top_skills)
        opening = (
            f"[Company Name] is hiring a {recommendations.suggested_job_title} in {location}. "
            f"Based on {total} relevant market postings analysed, strong candidates typically bring "
            f"hands-on experience with {skills_phrase}."
        )
    else:
        opening = (
            f"[Company Name] is hiring a {recommendations.suggested_job_title} in {location}. "
            f"[Insert 2-3 sentences describing the team's mission and core day-to-day responsibilities.]"
        )

    positioning = (
        f"Market analysis across {total} postings from {metrics.demand.unique_employers_count} "
        f"unique employer(s) indicates a '{metrics.hiring_outlook['classification']}' posting-side "
        f"market."
        if metrics.hiring_outlook
        else f"Positioned using {total} collected postings for {recommendations.suggested_job_title} in {location}."
    )

    if recommendations.salary_band_available:
        comp_statement = (
            f"Indicative market middle-50% band: {recommendations.suggested_salary_band} "
            f"({recommendations.salary_band_note or 'based on comparable non-predicted postings'}). "
            f"Non-predicted pay was listed in {metrics.compensation.disclosure_rate_pct:.1f}% of postings."
        )
    else:
        comp_statement = (
            "Reliable market salary information was unavailable from the collected sample. "
            "[Insert approved compensation band and bonus/equity structure before publishing.]"
        )

    work_modes = [
        s for s in (breakdown or [])
        if s.dimension == "work_mode" and s.label != "Unknown / Not specified" and s.posting_count > 0
    ]
    if work_modes:
        mode_summary = ", ".join(f"{s.label} ({s.percentage:.0f}%)" for s in work_modes)
        work_note = (
            f"Observed work arrangements in collected postings: {mode_summary}. "
            f"[Confirm employer's actual work mode: On-site / Hybrid / Remote.]"
        )
    else:
        work_note = (
            "Work arrangement was not widely specified in the collected postings. "
            "[Specify On-site, Hybrid, or Remote expectations.]"
        )

    placeholders = [
        "[Company Name] and brief organization overview",
        "Role-specific responsibilities and reporting line",
        "Required experience level (not invented from market postings)",
        "Approved compensation range, benefits, and location/work-mode policy",
    ]

    return JobAdLead(
        recommended_title=recommendations.suggested_job_title,
        opening_description=opening,
        role_positioning=positioning,
        top_skills=top_skills,
        suggested_salary_band=recommendations.suggested_salary_band,
        compensation_statement=comp_statement,
        work_arrangement_note=work_note,
        placeholders_requiring_client_input=placeholders,
    )


def audit_existing_job_description(
    *,
    existing_jd: str,
    metrics: MarketMetrics,
    llm_client: Optional[ScoutLLMClient] = None,
) -> JobDescriptionAudit:
    """Mode 2 (Existing JD provided): Compare JD against MarketMetrics using normalized skill aliases."""
    extraction: JDExtractionResult
    if llm_client is not None:
        try:
            extraction = llm_client.extract_jd_details(existing_jd)
        except Exception as exc:
            logger.warning("Structured JD extraction failed; using conservative fallback: %s", exc)
            extraction = _deterministic_jd_fallback_extract(existing_jd)
    else:
        extraction = _deterministic_jd_fallback_extract(existing_jd)

    # Normalize detected skills using the exact same centralized alias dictionary as Batch 4
    detected_canonical: list[str] = []
    detected_set: set[str] = set()
    for raw in extraction.extracted_skills:
        norm = normalize_skill_name(raw)
        if norm and norm not in detected_set:
            detected_set.add(norm)
            detected_canonical.append(norm)

    weak_set: set[str] = set()
    for raw in extraction.weakly_mentioned_skills:
        norm = normalize_skill_name(raw)
        if norm and norm not in detected_set:
            weak_set.add(norm)

    market_items: list[SkillAuditItem] = []
    missing_items: list[SkillAuditItem] = []
    weak_items: list[SkillAuditItem] = []

    # Compare top 10 market-requested skills against the normalized JD skills
    for sf in metrics.top_skills[:10]:
        if sf.skill in detected_set:
            item = SkillAuditItem(
                skill=sf.skill,
                market_posting_count=sf.posting_count,
                market_percentage=sf.percentage,
                status="present",
                note=f"Present in existing JD; requested in {sf.posting_count} postings ({sf.percentage:.1f}%).",
            )
            market_items.append(item)
        elif sf.skill in weak_set:
            item = SkillAuditItem(
                skill=sf.skill,
                market_posting_count=sf.posting_count,
                market_percentage=sf.percentage,
                status="weakly_represented",
                note=(
                    f"Only weakly referenced in existing JD; requested in {sf.posting_count} "
                    f"postings ({sf.percentage:.1f}%)."
                ),
            )
            market_items.append(item)
            weak_items.append(item)
        else:
            item = SkillAuditItem(
                skill=sf.skill,
                market_posting_count=sf.posting_count,
                market_percentage=sf.percentage,
                status="missing",
                note=(
                    f"Missing from existing JD; requested in {sf.posting_count} of "
                    f"{sf.total_postings} postings ({sf.percentage:.1f}%)."
                ),
            )
            market_items.append(item)
            missing_items.append(item)

    # Validate salary transparency (cross-check LLM flag with conservative regex if needed)
    has_salary = bool(extraction.has_compensation_statement)
    detected_salary_text = extraction.detected_compensation_text
    if not has_salary:
        regex_match = _COMPENSATION_REGEX.search(existing_jd)
        if regex_match:
            has_salary = True
            detected_salary_text = regex_match.group(0).strip()

    disclosure_pct = metrics.compensation.disclosure_rate_pct
    if has_salary:
        sal_assessment = (
            f"Existing JD includes a compensation statement ({detected_salary_text or 'detected'}). "
            f"In the collected market sample, {disclosure_pct:.1f}% of postings included non-predicted pay."
        )
    else:
        sal_assessment = (
            f"No compensation range was detected in the existing JD. In the collected market sample, "
            f"{disclosure_pct:.1f}% of postings included non-predicted salary figures; adding a pay "
            f"band can improve alignment with transparent market ads."
        )

    salary_audit = SalaryTransparencyAudit(
        jd_includes_salary=has_salary,
        detected_statement=detected_salary_text,
        market_disclosure_rate_pct=disclosure_pct,
        assessment=sal_assessment,
    )

    observations: list[str] = [
        f"Analysed existing JD against {metrics.demand.total_relevant_postings} collected postings "
        f"({metrics.skill_extraction_coverage_pct:.1f}% skill extraction coverage).",
        f"Detected {len(detected_canonical)} normalized skill(s) in the provided JD.",
    ]
    if missing_items:
        top_missing = ", ".join(f"{m.skill} ({m.market_percentage:.0f}%)" for m in missing_items[:5])
        observations.append(f"High-frequency market skills absent from JD: {top_missing}.")

    suggestions: list[str] = []
    if missing_items:
        suggestions.append(
            "Review whether the top missing market skills ("
            + ", ".join(m.skill for m in missing_items[:3])
            + ") are genuinely required for this role and add them if applicable."
        )
    if weak_items:
        suggestions.append(
            "Clarify expectations for weakly represented skills: "
            + ", ".join(w.skill for w in weak_items[:3])
            + "."
        )
    if not has_salary:
        suggestions.append(
            "Consider adding an approved salary band to improve pay transparency."
        )
    if not suggestions:
        suggestions.append(
            "Existing JD covers the leading market skills and includes compensation details; "
            "verify title and work-mode alignment before publishing."
        )

    client_decisions = [
        "Confirm which missing market skills are truly mandatory vs. nice-to-have for your team.",
        "Approve any salary band or work-arrangement updates before external posting.",
    ]

    return JobDescriptionAudit(
        existing_jd_summary=extraction.jd_summary,
        detected_skills=detected_canonical,
        market_required_skills=market_items,
        missing_skills=missing_items,
        weakly_represented_skills=weak_items,
        salary_transparency=salary_audit,
        evidence_based_observations=observations,
        suggested_improvements=suggestions,
        client_decisions_required=client_decisions,
    )


def build_job_description_output(
    *,
    request: HiringRequest,
    metrics: MarketMetrics,
    recommendations: HiringRecommendations,
    breakdown: Optional[list[TitleWorkModeSlice]] = None,
    llm_client: Optional[ScoutLLMClient] = None,
) -> JobDescriptionOutput:
    """Dispatch Feature B to Mode 1 (Job Ad Lead) or Mode 2 (Existing JD Market-Gap Audit)."""
    if request.existing_jd and request.existing_jd.strip():
        audit = audit_existing_job_description(
            existing_jd=request.existing_jd,
            metrics=metrics,
            llm_client=llm_client,
        )
        return JobDescriptionOutput(mode="existing_jd_audit", jd_audit=audit)

    lead = generate_job_ad_lead(
        request=request,
        metrics=metrics,
        recommendations=recommendations,
        breakdown=breakdown,
    )
    return JobDescriptionOutput(mode="generated_lead", job_ad_lead=lead)
