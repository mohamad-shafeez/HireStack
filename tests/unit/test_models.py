"""Unit tests for foundational Pydantic data models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.models import (
    ConfidenceLevel,
    HiringOutlook,
    HiringOutlookLevel,
    HiringRecommendations,
    HiringRequest,
    JobPosting,
    MarketBrief,
    MarketInsight,
    RunNotes,
    SearchPlan,
)


def test_hiring_request_required_fields() -> None:
    req = HiringRequest(role="Data Analyst", location="Bangalore")
    assert req.role == "Data Analyst"
    assert req.location == "Bangalore"
    assert req.seniority is None
    assert req.existing_jd is None

    with pytest.raises(ValidationError):
        HiringRequest(role="", location="Bangalore")

    with pytest.raises(ValidationError):
        HiringRequest(role="Data Analyst", location=" ")


def test_hiring_request_optional_fields_and_existing_jd() -> None:
    req = HiringRequest(
        role="Data Analyst",
        location="Bangalore",
        seniority="2-4 years",
        work_mode="on-site",
        currency="inr",
        employment_type="full-time",
        additional_requirements="Must know SQL and Power BI",
        existing_jd="We are hiring a Data Analyst to build dashboards.",
    )
    assert req.currency == "INR"
    assert req.existing_jd == "We are hiring a Data Analyst to build dashboards."

    with pytest.raises(ValidationError):
        HiringRequest(role="Data Analyst", location="Bangalore", currency="12$")


def test_search_plan_validation_and_deduplication() -> None:
    plan = SearchPlan(
        primary_title="Data Analyst",
        alternative_titles=["Business Data Analyst", "business data analyst", "Reporting Analyst"],
        location="Bangalore",
        date_range_days=30,
        target_postings=100,
    )
    assert plan.alternative_titles == ["Business Data Analyst", "Reporting Analyst"]

    with pytest.raises(ValidationError):
        SearchPlan(primary_title="Data Analyst", location="Bangalore", date_range_days=0)


def test_job_posting_handles_missing_fields_honestly() -> None:
    posting = JobPosting(
        posting_id="post_001",
        source="adzuna",
        title="Data Analyst",
        company="  ",
        salary_min=None,
        salary_max=None,
    )
    assert posting.company is None
    assert posting.salary_min is None
    assert posting.salary_max is None
    assert posting.salary_currency is None
    assert posting.original_url is None

    with pytest.raises(ValidationError):
        JobPosting(
            posting_id="post_002",
            source="adzuna",
            title="Data Analyst",
            salary_min=120000,
            salary_max=90000,
        )


def test_market_brief_enum_validation() -> None:
    brief = MarketBrief(
        request=HiringRequest(role="Data Analyst", location="Bangalore"),
        summary="Strong employer demand across Bangalore with moderate salary disclosure.",
        insights=[
            MarketInsight(
                finding="SQL is the most frequently requested core skill.",
                confidence=ConfidenceLevel.HIGH,
                supporting_posting_count=42,
                evidence_ids=["post_001"],
            )
        ],
        recommendations=HiringRecommendations(
            suggested_job_title="Data Analyst",
            suggested_salary_band="INR 8L - 12L per year",
            recommended_skills=["SQL", "Python", "Power BI"],
        ),
        hiring_outlook=HiringOutlook(
            classification=HiringOutlookLevel.COMPETITIVE,
            reason="Multiple employers competing for overlapping SQL and BI profiles.",
        ),
        run_notes=RunNotes(postings_analysed=42),
    )
    assert brief.insights[0].confidence == ConfidenceLevel.HIGH
    assert brief.hiring_outlook.classification == HiringOutlookLevel.COMPETITIVE

    with pytest.raises(ValidationError):
        MarketInsight(
            finding="Invalid confidence test",
            confidence="Very High",  # type: ignore[arg-type]
            supporting_posting_count=10,
        )

    with pytest.raises(ValidationError):
        HiringOutlook(
            classification="Impossible",  # type: ignore[arg-type]
            reason="Should fail enum validation.",
        )
