"""Deterministic Hiring Outlook classifier (Favourable / Competitive / Hard to fill).

Critical limitation explicitly communicated in every rationale:
Job advertisements measure employer demand on job boards — they do NOT directly
measure candidate supply, applicant volume, or time-to-hire. The outlook is a
directional estimate based strictly on observed posting-side evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from app.models.analysis import CompensationMetrics, DemandMetrics, SkillFrequency
from app.models.market_brief import HiringOutlook, HiringOutlookLevel


@dataclass(frozen=True)
class HiringOutlookThresholds:
    """Transparent, configurable thresholds for posting-side outlook scoring."""

    min_evidence_postings: int = 10
    high_demand_postings: int = 40
    moderate_demand_postings: int = 15
    high_employer_competition: int = 15
    moderate_employer_competition: int = 6
    high_specialization_skill_count: int = 5
    core_skill_prevalence_pct: float = 40.0
    low_disclosure_pct: float = 25.0


def determine_hiring_outlook(
    *,
    demand: DemandMetrics,
    compensation: CompensationMetrics,
    skills: list[SkillFrequency],
    skill_coverage_pct: float = 100.0,
    thresholds: Optional[HiringOutlookThresholds] = None,
) -> HiringOutlook:
    """Classify market conditions into exactly one permitted HiringOutlookLevel.

    Transparent posting-side pressure score (0 to 5):
    - +2 if total_relevant_postings >= high_demand_postings (else +1 if >= moderate)
    - +2 if unique_employers_count >= high_employer_competition (else +1 if >= moderate)
    - +1 if >= high_specialization_skill_count distinct skills appear in >= 40% of postings
    Mapping:
    - score >= 4 -> Hard to fill
    - score >= 2 -> Competitive
    - score <= 1 -> Favourable
    """
    cfg = thresholds or HiringOutlookThresholds()
    total = demand.total_relevant_postings
    employers = demand.unique_employers_count

    if total == 0:
        return HiringOutlook(
            classification=HiringOutlookLevel.COMPETITIVE,
            reason=(
                "Directional estimate only (0 postings collected; job ads measure employer "
                "demand, not candidate supply): insufficient evidence to confirm favourable hiring."
            ),
        )

    score = 0
    if total >= cfg.high_demand_postings:
        score += 2
    elif total >= cfg.moderate_demand_postings:
        score += 1

    if employers >= cfg.high_employer_competition:
        score += 2
    elif employers >= cfg.moderate_employer_competition:
        score += 1

    core_skills = [s for s in skills if s.percentage >= cfg.core_skill_prevalence_pct]
    if len(core_skills) >= cfg.high_specialization_skill_count:
        score += 1

    if score >= 4:
        classification = HiringOutlookLevel.HARD_TO_FILL
        pressure_desc = "heavy competing demand"
    elif score >= 2:
        classification = HiringOutlookLevel.COMPETITIVE
        pressure_desc = "active competing demand"
    else:
        classification = HiringOutlookLevel.FAVOURABLE
        pressure_desc = "modest competing demand"

    evidence_note = ""
    if total < cfg.min_evidence_postings or skill_coverage_pct < 80.0:
        evidence_note = " Evidence is limited;"

    reason = (
        f"Directional posting-side estimate ({pressure_desc}: {total} postings across "
        f"{employers} employers, {len(core_skills)} high-prevalence skills).{evidence_note} "
        "Job ads reflect employer demand, not candidate supply."
    )

    # Keep safely within HiringOutlook.reason max_length=300
    if len(reason) > 295:
        reason = reason[:292].rstrip() + "..."

    return HiringOutlook(classification=classification, reason=reason)
