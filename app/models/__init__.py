"""Pydantic v2 domain models for HireStack (Talent Market Scout Agent)."""

from app.models.analysis import (
    AnalysisBatchInfo,
    BatchAnalysisResult,
    BatchSkillExtractionOutput,
    CompensationMetrics,
    DemandMetrics,
    EvidenceReference,
    InsightCandidate,
    MarketMetrics,
    PostingSkillExtraction,
    SkillFrequency,
    TitleWorkModeSlice,
)
from app.models.clarification import (
    ClarificationAnswerPayload,
    ClarityAssessment,
)
from app.models.market_brief import (
    BriefNarrativeDraft,
    ConfidenceLevel,
    HiringOutlook,
    HiringOutlookLevel,
    HiringRecommendations,
    JDExtractionResult,
    JobAdLead,
    JobDescriptionAudit,
    JobDescriptionOutput,
    MarketBrief,
    MarketInsight,
    RunNotes,
    SalaryTransparencyAudit,
    SkillAuditItem,
)
from app.models.postings import JobPosting
from app.models.requests import HiringRequest
from app.models.runs import RunStateResponse
from app.models.search import (
    SearchAttempt,
    SearchExpansionPlan,
    SearchPlan,
    SearchPlanDecisionPayload,
    SearchPlanStatus,
)
from app.models.trace import TraceEvent, build_trace_event_id

__all__ = [
    "AnalysisBatchInfo",
    "BatchAnalysisResult",
    "BatchSkillExtractionOutput",
    "BriefNarrativeDraft",
    "ClarificationAnswerPayload",
    "ClarityAssessment",
    "CompensationMetrics",
    "ConfidenceLevel",
    "DemandMetrics",
    "EvidenceReference",
    "HiringOutlook",
    "HiringOutlookLevel",
    "HiringRecommendations",
    "HiringRequest",
    "InsightCandidate",
    "JDExtractionResult",
    "JobAdLead",
    "JobDescriptionAudit",
    "JobDescriptionOutput",
    "JobPosting",
    "MarketBrief",
    "MarketInsight",
    "MarketMetrics",
    "PostingSkillExtraction",
    "RunNotes",
    "RunStateResponse",
    "SalaryTransparencyAudit",
    "SearchAttempt",
    "SearchExpansionPlan",
    "SearchPlan",
    "SearchPlanDecisionPayload",
    "SearchPlanStatus",
    "SkillAuditItem",
    "SkillFrequency",
    "TitleWorkModeSlice",
    "TraceEvent",
    "build_trace_event_id",
]
