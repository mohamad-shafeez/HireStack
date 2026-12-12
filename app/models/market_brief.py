"""Structured MarketBrief, Feature B JD Lead/Audit, and narrative draft Pydantic schemas."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.models.analysis import (
    CompensationMetrics,
    DemandMetrics,
    EvidenceReference,
    SkillFrequency,
    TitleWorkModeSlice,
)
from app.models.requests import HiringRequest


class ConfidenceLevel(str, Enum):
    """Required confidence tags on every market insight."""

    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class HiringOutlookLevel(str, Enum):
    """Required hiring outlook classifications (exactly one per brief)."""

    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


class MarketInsight(BaseModel):
    """An individual evidence-backed finding with confidence tag and posting count."""

    finding: str = Field(..., min_length=5)
    confidence: ConfidenceLevel
    supporting_posting_count: int = Field(..., ge=0)
    evidence_ids: list[str] = Field(default_factory=list)
    basis: Optional[str] = Field(default=None)
    limitations: list[str] = Field(default_factory=list)


class HiringRecommendations(BaseModel):
    """Actionable job-ad guidance for a CSM to share with a client."""

    suggested_job_title: str = Field(..., min_length=2)
    suggested_salary_band: str = Field(..., min_length=2)
    recommended_skills: list[str] = Field(default_factory=list)
    salary_band_available: bool = Field(default=False)
    salary_band_note: Optional[str] = Field(default=None)
    title_rationale: Optional[str] = Field(default=None)


class HiringOutlook(BaseModel):
    """Directional market outlook classification with a one-line justification."""

    classification: HiringOutlookLevel
    reason: str = Field(..., min_length=5, max_length=350)


class RunNotes(BaseModel):
    """Audit trail of questions, answers, postings analysed, assumptions, and limitations."""

    original_request_summary: Optional[str] = Field(default=None)
    questions_asked: list[str] = Field(default_factory=list)
    answers_received: list[str] = Field(default_factory=list)
    postings_analysed: int = Field(default=0, ge=0)
    analysis_coverage_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    search_plan_assumptions: list[str] = Field(default_factory=list)
    search_limitations: list[str] = Field(default_factory=list)
    failed_batches: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Feature B: Client-Ready JD Lead & Market-Gap Audit
# ---------------------------------------------------------------------------


class JobAdLead(BaseModel):
    """Mode 1 (No existing JD): Copy-paste-ready market-informed job-ad lead."""

    recommended_title: str = Field(..., min_length=2)
    opening_description: str = Field(..., min_length=10)
    role_positioning: str = Field(..., min_length=10)
    top_skills: list[str] = Field(default_factory=list)
    suggested_salary_band: str = Field(..., min_length=2)
    compensation_statement: str = Field(..., min_length=5)
    work_arrangement_note: str = Field(..., min_length=5)
    placeholders_requiring_client_input: list[str] = Field(default_factory=list)
    draft_notice: str = Field(
        default=(
            "Market-informed draft generated from collected job postings; "
            "requires client review to add company-specific details, responsibilities, and benefits."
        )
    )


class SkillAuditItem(BaseModel):
    """Comparison of one market-demanded skill against the provided existing JD."""

    skill: str = Field(..., min_length=1)
    market_posting_count: int = Field(..., ge=0)
    market_percentage: float = Field(..., ge=0.0, le=100.0)
    status: Literal["present", "missing", "weakly_represented"]
    note: str = Field(..., min_length=3)


class SalaryTransparencyAudit(BaseModel):
    """Audit of whether the provided existing JD discloses compensation."""

    jd_includes_salary: bool = Field(default=False)
    detected_statement: Optional[str] = Field(default=None)
    market_disclosure_rate_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    assessment: str = Field(..., min_length=5)


class JobDescriptionAudit(BaseModel):
    """Mode 2 (Existing JD provided): Evidence-backed Market-Gap Audit."""

    existing_jd_summary: str = Field(..., min_length=5)
    detected_skills: list[str] = Field(default_factory=list)
    market_required_skills: list[SkillAuditItem] = Field(default_factory=list)
    missing_skills: list[SkillAuditItem] = Field(default_factory=list)
    weakly_represented_skills: list[SkillAuditItem] = Field(default_factory=list)
    salary_transparency: SalaryTransparencyAudit
    evidence_based_observations: list[str] = Field(default_factory=list)
    suggested_improvements: list[str] = Field(default_factory=list)
    client_decisions_required: list[str] = Field(default_factory=list)


class JobDescriptionOutput(BaseModel):
    """Unified Feature B payload attached to MarketBrief and /job-description endpoint."""

    mode: Literal["generated_lead", "existing_jd_audit"]
    job_ad_lead: Optional[JobAdLead] = Field(default=None)
    jd_audit: Optional[JobDescriptionAudit] = Field(default=None)


# ---------------------------------------------------------------------------
# Structured LLM helper schemas (wording & JD extraction only; Python owns math)
# ---------------------------------------------------------------------------


class BriefNarrativeDraft(BaseModel):
    """Structured LLM output for natural-language summary & recommendation wording.

    Numerical stats, confidence tags, and evidence IDs are always reconciled
    deterministically against Python MarketMetrics.
    """

    summary: str = Field(..., min_length=20, max_length=900)
    insight_wordings: list[str] = Field(
        default_factory=list,
        description="Optional polished wording aligned 1-to-1 with input InsightCandidates.",
    )
    title_rationale: Optional[str] = Field(default=None, max_length=300)
    salary_band_note: Optional[str] = Field(default=None, max_length=300)


class JDExtractionResult(BaseModel):
    """Structured LLM extraction of skills and compensation statement from an existing JD."""

    extracted_skills: list[str] = Field(default_factory=list)
    weakly_mentioned_skills: list[str] = Field(default_factory=list)
    has_compensation_statement: bool = Field(default=False)
    detected_compensation_text: Optional[str] = Field(default=None)
    jd_summary: str = Field(..., min_length=5, max_length=400)


class MarketBrief(BaseModel):
    """Final validated structured market brief (rendered as both JSON and Markdown).

    Covers all five required assessment sections:
    1. Summary
    2. Insights (with confidence tags, per-insight posting counts, and evidence IDs)
    3. Recommendations (title, salary band, top skills)
    4. Hiring outlook (Favourable / Competitive / Hard to fill + one-line reason)
    5. Run notes (questions, answers, postings analysed, assumptions, limitations)
    Plus Feature A (title/work-mode breakdown), Feature B (JD lead or audit), and
    traceable EvidenceReference records for Batch 6 Feature C.
    """

    run_id: Optional[str] = Field(default=None)
    generated_at_utc: Optional[str] = Field(default=None)
    report_status: Literal[
        "generated",
        "generated_with_fallback",
        "generated_with_limitations",
        "failed",
    ] = Field(default="generated")
    generation_mechanism: str = Field(default="primary_llm")

    request: HiringRequest
    summary: str = Field(..., min_length=10, description="2-3 sentence market overview.")
    demand_and_volume: Optional[DemandMetrics] = Field(default=None)
    compensation: Optional[CompensationMetrics] = Field(default=None)
    skills: list[SkillFrequency] = Field(default_factory=list)
    insights: list[MarketInsight] = Field(default_factory=list)
    recommendations: HiringRecommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes = Field(default_factory=RunNotes)

    title_and_work_mode_breakdown: list[TitleWorkModeSlice] = Field(default_factory=list)
    job_description: Optional[JobDescriptionOutput] = Field(default=None)
    evidence_references: list[EvidenceReference] = Field(default_factory=list)
