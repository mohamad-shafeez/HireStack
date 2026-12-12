"""Market analysis, batch processing, confidence, and evidence-reference models."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class EvidenceReference(BaseModel):
    """Traceable pointer from a market finding back to an actual job posting."""

    posting_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    company: Optional[str] = Field(default=None)
    location: Optional[str] = Field(default=None)
    original_url: Optional[str] = Field(default=None)
    source: Optional[str] = Field(default=None)
    context: Optional[str] = Field(default=None)


class AnalysisBatchInfo(BaseModel):
    """Metadata describing one analysis batch dispatched via LangGraph Send."""

    batch_id: str = Field(..., min_length=1)
    batch_index: int = Field(..., ge=0)
    posting_ids: list[str] = Field(default_factory=list)
    posting_count: int = Field(..., ge=0)
    status: str = Field(default="pending")


class PostingSkillExtraction(BaseModel):
    """Skills extracted from a single posting (counted at most once per posting)."""

    posting_id: str = Field(..., min_length=1)
    skills: list[str] = Field(default_factory=list)
    evidence_excerpt: Optional[str] = Field(default=None)
    status: str = Field(default="extracted")


class BatchSkillExtractionOutput(BaseModel):
    """Structured LLM output schema for one parallel skill-extraction batch."""

    extractions: list[PostingSkillExtraction] = Field(default_factory=list)


class BatchAnalysisResult(BaseModel):
    """Structured result returned by one parallel LangGraph Send batch worker."""

    batch_id: str = Field(..., min_length=1)
    batch_index: int = Field(default=0, ge=0)
    posting_ids: list[str] = Field(default_factory=list)
    posting_count: int = Field(..., ge=0)
    status: str = Field(default="completed")
    extracted_skills: list[PostingSkillExtraction] = Field(default_factory=list)
    invalid_posting_ids_discarded: list[str] = Field(default_factory=list)
    error_message: Optional[str] = Field(default=None)
    warnings: list[str] = Field(default_factory=list)


class DemandMetrics(BaseModel):
    """Deterministic demand and volume statistics computed from collected postings."""

    total_relevant_postings: int = Field(default=0, ge=0)
    dated_postings_count: int = Field(default=0, ge=0)
    missing_date_count: int = Field(default=0, ge=0)
    date_coverage_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    recent_postings_count: int = Field(default=0, ge=0)
    date_range_days: int = Field(default=30, ge=1)
    recency_breakdown: dict[str, int] = Field(default_factory=dict)
    unique_employers_count: int = Field(default=0, ge=0)
    top_employers: list[dict[str, int | str]] = Field(default_factory=list)
    employer_concentration_top3_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    reference_date_utc: Optional[str] = Field(default=None)


class CompensationMetrics(BaseModel):
    """Normalized compensation statistics in a single reporting currency and period."""

    reporting_currency: Optional[str] = Field(default=None)
    reporting_period: str = Field(default="annual")
    disclosed_count: int = Field(default=0, ge=0)
    employer_disclosed_count: int = Field(default=0, ge=0)
    predicted_salary_count: int = Field(default=0, ge=0)
    unknown_provenance_count: int = Field(default=0, ge=0)
    no_salary_count: int = Field(default=0, ge=0)
    total_postings: int = Field(default=0, ge=0)
    disclosure_rate_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    valid_comparable_count: int = Field(default=0, ge=0)
    incomplete_range_count: int = Field(default=0, ge=0)
    min_salary: Optional[float] = Field(default=None, ge=0.0)
    p25_salary: Optional[float] = Field(default=None, ge=0.0)
    median_salary: Optional[float] = Field(default=None, ge=0.0)
    p75_salary: Optional[float] = Field(default=None, ge=0.0)
    max_salary: Optional[float] = Field(default=None, ge=0.0)
    middle_50_range: Optional[list[float]] = Field(default=None)
    percentile_method: str = Field(default="linear_interpolation")
    excluded_incompatible_count: int = Field(default=0, ge=0)
    excluded_unknown_currency_count: int = Field(default=0, ge=0)
    excluded_incompatible_currency_count: int = Field(default=0, ge=0)
    excluded_unknown_period_count: int = Field(default=0, ge=0)
    excluded_predicted_count: int = Field(default=0, ge=0)
    excluded_unknown_provenance_count: int = Field(default=0, ge=0)
    assumptions: list[str] = Field(default_factory=list)
    normalization_notes: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class SkillFrequency(BaseModel):
    """Aggregated demand for one canonical skill across relevant postings."""

    skill: str = Field(..., min_length=1)
    posting_count: int = Field(..., ge=0)
    total_postings: int = Field(..., ge=0)
    analyzed_postings_count: int = Field(default=0, ge=0)
    percentage: float = Field(..., ge=0.0, le=100.0)
    confidence: Optional[str] = Field(default=None)
    evidence_ids: list[str] = Field(default_factory=list)


class InsightCandidate(BaseModel):
    """Confidence-tagged analytical insight candidate consumed by Batch 5 brief generation."""

    category: str = Field(..., min_length=1)
    finding: str = Field(..., min_length=5)
    confidence: str = Field(..., description="'High', 'Medium', or 'Low'.")
    supporting_posting_count: int = Field(..., ge=0)
    evidence_ids: list[str] = Field(default_factory=list)
    basis: str = Field(..., min_length=3)
    limitations: list[str] = Field(default_factory=list)


class TitleWorkModeSlice(BaseModel):
    """Deterministic breakdown slice for Feature A (Title-Variant & Work-Mode Breakdown)."""

    dimension: str = Field(..., description="'title_variant' or 'work_mode'.")
    label: str = Field(..., min_length=1)
    posting_count: int = Field(..., ge=0)
    percentage: float = Field(default=0.0, ge=0.0, le=100.0)
    median_salary: Optional[float] = Field(default=None, ge=0.0)
    reporting_currency: Optional[str] = Field(default=None)
    salary_disclosed_count: int = Field(default=0, ge=0)
    evidence_ids: list[str] = Field(default_factory=list)


class MarketMetrics(BaseModel):
    """Aggregated deterministic metrics passed into Batch 5 final brief generation."""

    analysis_reference_date: Optional[str] = Field(default=None)
    total_batches: int = Field(default=0, ge=0)
    completed_batches: int = Field(default=0, ge=0)
    failed_batches: int = Field(default=0, ge=0)
    skill_extraction_coverage_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    demand: DemandMetrics = Field(default_factory=DemandMetrics)
    compensation: CompensationMetrics = Field(default_factory=CompensationMetrics)
    top_skills: list[SkillFrequency] = Field(default_factory=list)
    insight_candidates: list[InsightCandidate] = Field(default_factory=list)
    hiring_outlook: Optional[dict[str, Any]] = Field(default=None)
    title_and_work_mode_breakdown: list[TitleWorkModeSlice] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
