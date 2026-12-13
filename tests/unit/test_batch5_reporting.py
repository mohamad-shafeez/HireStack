"""Batch 5 Unit Tests (A–X): MarketBrief validation, JSON/Markdown rendering, retry/fallback & SQLite persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.models.analysis import (
    CompensationMetrics,
    DemandMetrics,
    EvidenceReference,
    InsightCandidate,
    MarketMetrics,
    SkillFrequency,
)
from app.models.market_brief import (
    BriefNarrativeDraft,
    ConfidenceLevel,
    HiringOutlook,
    HiringOutlookLevel,
    HiringRecommendations,
    MarketBrief,
    MarketInsight,
    RunNotes,
)
from app.models.postings import JobPosting
from app.models.requests import HiringRequest
from app.models.search import SearchPlan
from app.services.reporting.brief_generator import generate_validated_market_brief
from app.services.reporting.json_renderer import parse_brief_json, render_brief_json
from app.services.reporting.markdown_renderer import render_brief_markdown
from app.services.reporting.recommendations import build_hiring_recommendations
from app.services.reporting.validation import (
    validate_market_brief,
    validate_narrative_numbers,
)
from app.storage.database import DatabaseManager
from tests.fixtures.stub_llm import StubScoutLLMClient


def _sample_postings() -> list[JobPosting]:
    return [
        JobPosting(
            posting_id=f"post_{i}",
            title="Data Analyst" if i <= 3 else "Business Data Analyst",
            company=f"Company {((i - 1) % 3) + 1}",
            location="Bangalore",
            work_mode="hybrid" if i % 2 == 0 else "remote",
            description="Requires Python, SQL, Power BI, Tableau, Excel, and dbt.",
            salary_min=800000 + (i * 50000),
            salary_max=1000000 + (i * 50000),
            salary_currency="INR",
            salary_period="annual",
            salary_is_predicted=False,
            posted_at=datetime(2026, 12, 10, tzinfo=timezone.utc),
            source="adzuna",
        )
        for i in range(1, 7)
    ]


def _sample_metrics(
    *,
    with_salary: bool = True,
    total_postings: int = 6,
) -> MarketMetrics:
    comp = (
        CompensationMetrics(
            total_postings=total_postings,
            disclosed_count=6,
            employer_disclosed_count=6,
            predicted_salary_count=0,
            valid_comparable_count=6,
            disclosure_rate_pct=100.0,
            reporting_currency="INR",
            min_salary=900000.0,
            p25_salary=987500.0,
            median_salary=1075000.0,
            p75_salary=1162500.0,
            max_salary=1200000.0,
            middle_50_range=[987500.0, 1162500.0],
            assumptions=["Midpoint of min/max used for annual comparable postings."],
        )
        if with_salary
        else CompensationMetrics(
            total_postings=total_postings,
            disclosed_count=0,
            employer_disclosed_count=0,
            predicted_salary_count=0,
            valid_comparable_count=0,
            disclosure_rate_pct=0.0,
            reporting_currency="INR",
            normalization_notes=["No non-predicted salaries were reported in collected postings."],
        )
    )
    return MarketMetrics(
        demand=DemandMetrics(
            total_relevant_postings=total_postings,
            unique_employers_count=3,
            recent_postings_count=total_postings,
            recency_breakdown={"last_7_days": total_postings, "last_30_days": total_postings},
            employer_concentration_top3_pct=100.0,
            top_employers=[
                {"company": "Company 1", "count": 2},
                {"company": "Company 2", "count": 2},
                {"company": "Company 3", "count": 2},
            ],
        ),
        compensation=comp,
        top_skills=[
            SkillFrequency(skill="SQL", posting_count=6, total_postings=total_postings, percentage=100.0, evidence_ids=["post_1", "post_2"]),
            SkillFrequency(skill="Python", posting_count=5, total_postings=total_postings, percentage=83.3, evidence_ids=["post_1", "post_3"]),
            SkillFrequency(skill="Power BI", posting_count=4, total_postings=total_postings, percentage=66.7, evidence_ids=["post_2", "post_4"]),
            SkillFrequency(skill="Tableau", posting_count=3, total_postings=total_postings, percentage=50.0, evidence_ids=["post_1", "post_5"]),
            SkillFrequency(skill="Excel", posting_count=3, total_postings=total_postings, percentage=50.0, evidence_ids=["post_2", "post_6"]),
            SkillFrequency(skill="dbt", posting_count=2, total_postings=total_postings, percentage=33.3, evidence_ids=["post_3", "post_6"]),
        ],
        insight_candidates=[
            InsightCandidate(
                category="demand",
                finding="6 relevant postings across 3 unique employers.",
                confidence="Low",
                supporting_posting_count=6,
                evidence_ids=["post_1", "post_2", "post_3"],
                basis="6 relevant postings collected.",
            ),
            InsightCandidate(
                category="compensation",
                finding="Median non-predicted annual salary is INR 1,075,000 across 6 observations." if with_salary else "No non-predicted salary data available.",
                confidence="Low",
                supporting_posting_count=6 if with_salary else 0,
                evidence_ids=["post_1", "post_2"] if with_salary else [],
                basis="6 comparable non-predicted observations." if with_salary else "0 comparable observations.",
            ),
            InsightCandidate(
                category="skills",
                finding="SQL (100.0%) and Python (83.3%) are the most requested skills.",
                confidence="Low",
                supporting_posting_count=6,
                evidence_ids=["post_1", "post_3"],
                basis="Skill extraction across 6 postings.",
            ),
        ],
        hiring_outlook={
            "classification": "Competitive",
            "reason": "Moderate posting volume across 3 employers; job ads reflect posting demand rather than candidate supply.",
        },
        skill_extraction_coverage_pct=100.0,
        limitations=[],
    )


def test_a_b_c_d_e_f_h_l_market_brief_validation_and_required_sections() -> None:
    """Tests A, B, C, D, E, F, H, L: Valid MarketBrief with all 5 sections, 1 outlook, confidence enums,
    accurate per-insight supporting counts, valid evidence IDs, metric consistency, and executive summary."""
    postings = _sample_postings()
    metrics = _sample_metrics(with_salary=True)
    request = HiringRequest(role="Data Analyst", location="Bangalore", currency="INR")
    llm = StubScoutLLMClient()

    brief, warnings = generate_validated_market_brief(
        run_id="run_test_valid",
        request=request,
        metrics=metrics,
        postings=postings,
        effective_currency="INR",
        llm_client=llm,
    )

    # A & B: Pydantic validation & all 5 required sections present
    assert isinstance(brief, MarketBrief)
    assert brief.demand_and_volume is not None and brief.demand_and_volume.total_relevant_postings == 6
    assert brief.compensation.valid_comparable_count == 6
    assert len(brief.skills) == 6
    assert brief.recommendations is not None
    assert brief.hiring_outlook is not None

    # C: Exactly one valid hiring outlook enum
    assert brief.hiring_outlook.classification in {
        HiringOutlookLevel.FAVOURABLE,
        HiringOutlookLevel.HARD_TO_FILL,
        HiringOutlookLevel.COMPETITIVE,
    }

    # D, E, F: Confidence enum, per-insight support counts, valid evidence IDs
    valid_ids = {p.posting_id for p in postings}
    assert len(brief.insights) >= 3
    for ins in brief.insights:
        assert ins.confidence in {ConfidenceLevel.HIGH, ConfidenceLevel.MEDIUM, ConfidenceLevel.LOW}
        assert 0 <= ins.supporting_posting_count <= 6
        for eid in ins.evidence_ids:
            assert eid in valid_ids

    # H: Metric consistency passes validator with zero errors
    errors = validate_market_brief(brief, metrics=metrics, postings=postings)
    assert errors == []

    # L: Non-empty executive summary referencing grounded numbers
    assert len(brief.summary) >= 40
    assert "6" in brief.summary
    assert brief.report_status == "generated"
    assert brief.generation_mechanism == "primary_llm"
    assert warnings == []


def test_g_invalid_evidence_ids_and_invalid_confidence_rejected() -> None:
    """Test G & D: Invalid evidence IDs are rejected by validate_market_brief; invalid confidence fails Pydantic."""
    postings = _sample_postings()
    metrics = _sample_metrics(with_salary=True)
    request = HiringRequest(role="Data Analyst", location="Bangalore", currency="INR")

    brief, _ = generate_validated_market_brief(
        run_id="run_test_bad_ev",
        request=request,
        metrics=metrics,
        postings=postings,
        llm_client=StubScoutLLMClient(),
    )

    # Inject a fabricated evidence ID into an insight and verify rejection
    tampered = brief.model_copy(deep=True)
    tampered.insights[0].evidence_ids.append("fabricated_posting_999")
    errors = validate_market_brief(
        tampered,
        metrics=metrics,
        postings=postings,
    )
    assert any("fabricated_posting_999" in err for err in errors)

    # Invalid confidence enum must fail Pydantic validation
    with pytest.raises(ValidationError):
        MarketInsight(
            finding="Test insight",
            confidence="SuperHigh",  # type: ignore[arg-type]
            supporting_posting_count=5,
        )


def test_i_j_k_salary_recommendations_and_top_five_skills() -> None:
    """Tests I, J, K: Salary recommendation present with sufficient data, absent without data, top 5 skills."""
    metrics_with = _sample_metrics(with_salary=True)
    rec_with = build_hiring_recommendations(primary_title="Data Analyst", metrics=metrics_with)

    # I: Salary band reflects real median/min/max
    assert rec_with.suggested_salary_band is not None
    assert "INR" in rec_with.suggested_salary_band
    assert "987,500" in rec_with.suggested_salary_band and "1,162,500" in rec_with.suggested_salary_band

    # K: Top 5 skills capped at 5 in exact frequency order
    assert rec_with.recommended_skills == ["SQL", "Python", "Power BI", "Tableau", "Excel"]
    assert len(rec_with.recommended_skills) == 5

    # J: Salary recommendation explicitly absent / honest when evidence is insufficient
    metrics_without = _sample_metrics(with_salary=False)
    rec_without = build_hiring_recommendations(primary_title="Data Analyst", metrics=metrics_without)
    assert rec_without.suggested_salary_band is None or "not available" in rec_without.suggested_salary_band.lower() or "insufficient" in rec_without.suggested_salary_band.lower()


def test_m_n_o_p_q_json_roundtrip_markdown_consistency_and_missing_data() -> None:
    """Tests M, N, O, P, Q: JSON serialization, round-trip validation, Markdown rendering,
    exact JSON/Markdown consistency, and honest missing-data handling."""
    postings = _sample_postings()
    metrics_missing_salary = _sample_metrics(with_salary=False)
    request = HiringRequest(role="Data Analyst", location="Bangalore", currency="INR")

    brief, _ = generate_validated_market_brief(
        run_id="run_test_render",
        request=request,
        metrics=metrics_missing_salary,
        postings=postings,
        effective_currency="INR",
        llm_client=StubScoutLLMClient(),
    )

    # M & N: JSON serialization and round-trip equality
    json_text = render_brief_json(brief)
    restored = parse_brief_json(json_text)
    assert restored.model_dump(mode="json") == brief.model_dump(mode="json")

    # O, P, Q: Markdown rendering matches JSON fields and discloses missing salary honestly
    md_text = render_brief_markdown(brief)
    assert "Data Analyst" in md_text
    assert "Bangalore" in md_text
    assert "## " in md_text
    assert "SQL" in md_text
    assert "Competitive" in md_text
    # Q: Missing salary is disclosed transparently (no fabricated currency range)
    assert "non-predicted" in md_text.lower() or "no comparable" in md_text.lower() or "not available" in md_text.lower()


def test_r_s_malformed_structured_output_retry_and_bounded_limit() -> None:
    """Tests R & S: Transient primary failure succeeds on retry; persistent failure stops at bounded retry limit."""
    postings = _sample_postings()
    metrics = _sample_metrics(with_salary=True)
    request = HiringRequest(role="Data Analyst", location="Bangalore", currency="INR")
    settings = Settings(_env_file=None, brief_generation_max_retries=2)

    # R: Fails once, succeeds on retry 2
    llm_retry_ok = StubScoutLLMClient(fail_brief_attempts=1)
    brief_ok, _ = generate_validated_market_brief(
        run_id="run_retry_ok",
        request=request,
        metrics=metrics,
        postings=postings,
        llm_client=llm_retry_ok,
        settings=settings,
    )
    assert llm_retry_ok.brief_primary_calls == 2
    assert brief_ok.report_status == "generated"
    assert brief_ok.generation_mechanism == "primary_llm_after_retry"

    # S: Bounded retry limit — never exceeds max_retries + 1 primary attempts
    llm_always_fail = StubScoutLLMClient(fail_brief_attempts=10, has_fallback_model=False)
    brief_fb, warnings = generate_validated_market_brief(
        run_id="run_retry_cap",
        request=request,
        metrics=metrics,
        postings=postings,
        llm_client=llm_always_fail,
        settings=settings,
    )
    assert llm_always_fail.brief_primary_calls == settings.brief_generation_max_retries + 1
    assert brief_fb.report_status == "generated_with_fallback"
    assert brief_fb.generation_mechanism == "deterministic_fallback"
    assert len(warnings) >= 1


def test_t_u_v_fallback_model_activation_and_deterministic_safe_fallback() -> None:
    """Tests T, U, V: Fallback model activates when primary fails; when both fail, deterministic safe fallback succeeds."""
    postings = _sample_postings()
    metrics = _sample_metrics(with_salary=True)
    request = HiringRequest(role="Data Analyst", location="Bangalore", currency="INR")
    settings = Settings(_env_file=None, brief_generation_max_retries=1)

    # T: Primary fails all attempts -> fallback model succeeds
    llm_fallback_ok = StubScoutLLMClient(
        fail_brief_attempts=5,
        has_fallback_model=True,
        fail_fallback_brief=False,
    )
    brief_fb_model, _ = generate_validated_market_brief(
        run_id="run_fb_model",
        request=request,
        metrics=metrics,
        postings=postings,
        llm_client=llm_fallback_ok,
        settings=settings,
    )
    assert llm_fallback_ok.brief_primary_calls == 2
    assert llm_fallback_ok.brief_fallback_calls == 1
    assert brief_fb_model.generation_mechanism == "fallback_llm"
    assert brief_fb_model.report_status == "generated_with_fallback"

    # U & V: Both primary AND fallback fail -> deterministic Python safe fallback builds valid brief
    llm_both_fail = StubScoutLLMClient(
        fail_brief_attempts=5,
        has_fallback_model=True,
        fail_fallback_brief=True,
    )
    brief_det, warnings = generate_validated_market_brief(
        run_id="run_both_fail",
        request=request,
        metrics=metrics,
        postings=postings,
        llm_client=llm_both_fail,
        settings=settings,
    )
    assert llm_both_fail.brief_primary_calls == 2
    assert llm_both_fail.brief_fallback_calls == 1
    assert brief_det.report_status == "generated_with_fallback"
    assert brief_det.generation_mechanism == "deterministic_fallback"
    assert validate_market_brief(
        brief_det,
        metrics=metrics,
        postings=postings,
    ) == []
    assert any("deterministic" in w.lower() or "fallback" in w.lower() for w in warnings)


def test_w_x_sqlite_report_persistence_and_idempotency(tmp_path: Path) -> None:
    """Tests W & X: SQLite persists JSON + Markdown reports and repeated saves for same run_id are idempotent."""
    db_path = tmp_path / "reports_test.db"
    db = DatabaseManager(db_path)
    db.initialize_directory()

    postings = _sample_postings()
    metrics = _sample_metrics(with_salary=True)
    request = HiringRequest(role="Data Analyst", location="Bangalore", currency="INR")
    brief, _ = generate_validated_market_brief(
        run_id="run_persist_001",
        request=request,
        metrics=metrics,
        postings=postings,
        llm_client=StubScoutLLMClient(),
    )
    md_text = render_brief_markdown(brief)

    # W: Save and retrieve
    db.save_run_report(run_id="run_persist_001", brief=brief, markdown_text=md_text)
    saved = db.get_run_report("run_persist_001")
    assert saved is not None
    assert saved["run_id"] == "run_persist_001"
    assert saved["report_status"] == "generated"
    assert saved["generation_mechanism"] == "primary_llm"
    assert saved["brief"].run_id == "run_persist_001"
    assert saved["markdown"] == md_text

    # X: Re-saving same run_id updates in place without duplicating rows
    db.save_run_report(run_id="run_persist_001", brief=brief, markdown_text=md_text)
    with db.get_connection() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM run_reports WHERE run_id = ?",
            ("run_persist_001",),
        ).fetchone()[0]
    assert count == 1


class _HallucinatingNarrativeLLM(StubScoutLLMClient):
    """Stub LLM injecting unsupported numeric figures into brief summary and insight wordings."""

    def __init__(self, *, bad_summary: bool = True, bad_insights: bool = True) -> None:
        super().__init__()
        self.bad_summary = bad_summary
        self.bad_insights = bad_insights

    def generate_brief_narrative(
        self,
        *,
        request: HiringRequest,
        metrics: MarketMetrics,
        recommendations: HiringRecommendations,
        corrective_error: Optional[str] = None,
        use_fallback: bool = False,
    ) -> BriefNarrativeDraft:
        if use_fallback:
            self.brief_fallback_calls += 1
        else:
            self.brief_primary_calls += 1

        summary = (
            "Analysis of 999 postings across 88 employers indicates median salary INR 5,000,000."
            if self.bad_summary
            else super().generate_brief_narrative(
                request=request,
                metrics=metrics,
                recommendations=recommendations,
                corrective_error=corrective_error,
                use_fallback=use_fallback,
            ).summary
        )
        wordings = (
            [
                "Demand is surging with 999 relevant postings across 88 employers.",
                "Pay median is INR 5,000,000 from 42 observations.",
                "SQL appears in 47.5% of job ads.",
            ]
            if self.bad_insights
            else []
        )
        return BriefNarrativeDraft(summary=summary, insight_wordings=wordings)


def test_us3_narrative_numerical_validation_rejects_fabricated_numbers_and_recovers() -> None:
    """T016: Unsupported numbers in LLM summary or insight_wordings are caught and replaced deterministically."""
    postings = _sample_postings()
    metrics = _sample_metrics(with_salary=True)
    request = HiringRequest(role="Data Analyst", location="Bangalore", currency="INR")
    rec = build_hiring_recommendations(primary_title="Data Analyst", metrics=metrics)

    # Direct validator checks
    assert validate_narrative_numbers(
        "Across 6 relevant postings from 3 employers, median salary is INR 1,075,000 (middle 50% band).",
        metrics=metrics,
        recommendations=rec,
    ) == []
    bad_errs = validate_narrative_numbers(
        "Across 999 relevant postings, salary median is INR 5,000,000.",
        metrics=metrics,
        recommendations=rec,
    )
    assert len(bad_errs) >= 1

    # End-to-end brief synthesis retries boundedly on bad summary and falls back deterministically
    bad_llm = _HallucinatingNarrativeLLM(bad_summary=True, bad_insights=True)
    brief, warnings = generate_validated_market_brief(
        run_id="run_num_guard",
        request=request,
        metrics=metrics,
        postings=postings,
        llm_client=bad_llm,
        settings=Settings(_env_file=None, brief_generation_max_retries=1),
    )
    assert "999" not in brief.summary
    assert "5,000,000" not in brief.summary
    assert brief.generation_mechanism == "deterministic_fallback"
    assert all("999" not in ins.finding and "47.5%" not in ins.finding for ins in brief.insights)
    assert "999" not in render_brief_markdown(brief)
    assert len(warnings) >= 1

    # Manual tampering after generation fails validate_market_brief
    tampered = brief.model_copy(update={"summary": "Market shows 777 postings across 123 companies."})
    assert validate_market_brief(tampered, metrics=metrics, postings=postings) != []


def test_low_sample_salary_display_grammar_and_snippet_limitation() -> None:
    """Fix 3: Singular '1 comparable observation', suppressed <3 salary headlines, and snippet skill limitation."""
    postings = _sample_postings()
    low_comp_metrics = _sample_metrics(with_salary=True).model_copy(
        update={
            "compensation": CompensationMetrics(
                total_postings=6,
                disclosed_count=1,
                employer_disclosed_count=1,
                predicted_salary_count=0,
                valid_comparable_count=1,
                disclosure_rate_pct=16.7,
                reporting_currency="INR",
                min_salary=1200000.0,
                p25_salary=1200000.0,
                median_salary=1200000.0,
                p75_salary=1200000.0,
                max_salary=1200000.0,
                middle_50_range=[1200000.0, 1200000.0],
            ),
            "top_skills": [
                SkillFrequency(
                    skill="SQL",
                    posting_count=1,
                    total_postings=6,
                    percentage=16.7,
                    evidence_ids=["post_1"],
                )
            ],
            "insight_candidates": [
                InsightCandidate(
                    category="compensation",
                    finding="Annual employer-disclosed median salary is INR 1,200,000 (middle 50%: INR 1,200,000–1,200,000), based on 1 comparable postings.",
                    confidence="Low",
                    supporting_posting_count=1,
                    evidence_ids=["post_1"],
                    basis="1 comparable observation.",
                )
            ],
        }
    )

    brief, _ = generate_validated_market_brief(
        run_id="run_low_sample_salary",
        request=HiringRequest(role="Data Analyst", location="Bangalore", currency="INR"),
        metrics=low_comp_metrics,
        postings=postings,
        llm_client=None,
    )
    md_text = render_brief_markdown(brief)

    assert "1 comparable observation" in brief.summary
    assert "1 comparable observations" not in brief.summary
    assert "Insufficient comparable data (< 3 non-predicted observations)" in brief.summary
    assert "Insufficient comparable data (< 3 non-predicted observations)" in md_text
    assert "- **Median Salary:** Insufficient comparable data (< 3 non-predicted observations)" in md_text
    assert "- **Middle 50% Range (p25–p75):** Insufficient comparable data (< 3 non-predicted observations)" in md_text
    assert "INR 1,200,000" not in brief.insights[0].finding
    assert "1 supporting posting]" in md_text
    assert "1 supporting postings" not in md_text
    assert any("snippet-length" in lim.lower() for lim in brief.run_notes.limitations)
    assert "snippet-length descriptions" in md_text


def test_evidence_references_cap_500_and_markdown_20_note() -> None:
    """Evidence references retain up to 500 IDs while Markdown displays first 20 with a count note."""
    many_postings = [
        JobPosting(
            posting_id=f"post_{i}",
            title="Data Analyst",
            company=f"Company {i}",
            location="Bangalore",
            description="Requires Python and SQL.",
            posted_at=datetime(2026, 12, 10, tzinfo=timezone.utc),
            source="adzuna",
        )
        for i in range(1, 36)
    ]
    many_ids = [p.posting_id for p in many_postings]
    metrics = _sample_metrics(with_salary=True, total_postings=35).model_copy(
        update={
            "insight_candidates": [
                InsightCandidate(
                    category="demand",
                    finding="35 relevant postings across 35 unique employers.",
                    confidence="High",
                    supporting_posting_count=35,
                    evidence_ids=many_ids,
                    basis="35 relevant postings collected.",
                )
            ]
        }
    )

    brief, _ = generate_validated_market_brief(
        run_id="run_many_refs",
        request=HiringRequest(role="Data Analyst", location="Bangalore", currency="INR"),
        metrics=metrics,
        postings=many_postings,
        llm_client=StubScoutLLMClient(),
    )
    assert len(brief.evidence_references) == 35

    md_text = render_brief_markdown(brief)
    assert "`post_20`" in md_text
    assert "`post_21`" not in md_text
    assert "(Showing first 20 of 35 references; all 35 are listed in brief.json)" in md_text
