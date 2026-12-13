"""Unit tests for Batch 4 deterministic demand, compensation, skills, confidence, and outlook engines.

Covers Batch 4 Tests N through S, T through AH, AK through AP, and AT through AZ.
All fixtures are synthetic test postings clearly identified as test data.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.core.config import Settings
from app.models.analysis import BatchAnalysisResult, PostingSkillExtraction, SkillFrequency
from app.models.market_brief import ConfidenceLevel, HiringOutlookLevel
from app.models.postings import JobPosting, SalaryPeriod
from app.services.analysis.aggregation import aggregate_market_analysis
from app.services.analysis.compensation import calculate_compensation_metrics, linear_percentile
from app.services.analysis.confidence import build_insight_candidates, evaluate_confidence
from app.services.analysis.demand import calculate_demand_metrics, normalize_employer_name
from app.services.analysis.hiring_outlook import (
    HiringOutlookThresholds,
    determine_hiring_outlook,
)
from app.services.analysis.skills import aggregate_skills, normalize_skill_name
from app.services.job_search.normalization import normalize_adzuna_job
from tests.fixtures.fake_jobs_client import make_adzuna_raw_job

REF_UTC = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)


def _make_posting(
    idx: int,
    *,
    title: str = "Data Analyst",
    company: str | None = "Acme Corp",
    days_ago: int | None = 3,
    salary_min: float | None = None,
    salary_max: float | None = None,
    salary_currency: str | None = None,
    salary_period: SalaryPeriod | None = None,
    salary_is_predicted: bool | None = None,
    description: str | None = "SQL and Python required.",
) -> JobPosting:
    """Build one synthetic test JobPosting for deterministic unit testing."""
    posted_at = (REF_UTC - timedelta(days=days_ago)) if days_ago is not None else None
    return JobPosting(
        posting_id=f"test-post-{idx:04d}",
        source="synthetic_test",
        source_job_id=f"syn-{idx:04d}",
        title=title,
        company=company,
        location="Bangalore",
        description=description,
        posted_at=posted_at,
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency=salary_currency,
        salary_period=salary_period,
        salary_is_predicted=salary_is_predicted,
        original_url=f"https://example.test/jobs/{idx}",
    )


# ---------------------------------------------------------------------------
# Demand & Volume Analysis (Tests N - S)
# ---------------------------------------------------------------------------


def test_n_o_p_s_demand_totals_recency_distribution_and_missing_dates() -> None:
    """Tests N, O, P, S: Demand total, recent count, recency breakdown, and missing dates."""
    postings = [
        _make_posting(1, days_ago=1),     # last_7_days
        _make_posting(2, days_ago=7),     # last_7_days (inclusive boundary)
        _make_posting(3, days_ago=10),    # 8_to_14_days
        _make_posting(4, days_ago=25),    # 15_to_30_days
        _make_posting(5, days_ago=45),    # older_than_30_days
        _make_posting(6, days_ago=None),  # missing_date
    ]

    metrics = calculate_demand_metrics(
        postings,
        date_range_days=30,
        recent_window_days=7,
        reference_date=REF_UTC,
    )

    assert metrics.total_relevant_postings == 6
    assert metrics.dated_postings_count == 5
    assert metrics.missing_date_count == 1
    assert metrics.date_coverage_pct == round(5 / 6 * 100, 2)
    assert metrics.recent_postings_count == 2
    assert metrics.recency_breakdown == {
        "last_7_days": 2,
        "8_to_14_days": 1,
        "15_to_30_days": 1,
        "older_than_30_days": 1,
        "missing_date": 1,
    }
    assert metrics.reference_date_utc == REF_UTC.isoformat()


def test_q_and_r_top_employers_and_conservative_employer_normalization() -> None:
    """Tests Q & R: Top employer counts, concentration, and conservative whitespace/case normalization."""
    assert normalize_employer_name("  acme   labs  ") == "acme labs"
    assert normalize_employer_name("   ") is None
    assert normalize_employer_name(None) is None

    postings = [
        _make_posting(1, company="Acme Labs"),
        _make_posting(2, company="  acme   labs "),
        _make_posting(3, company="ACME LABS"),
        _make_posting(4, company="Acme Global"),  # Distinct company — must NOT merge with Acme Labs
        _make_posting(5, company="Beta Analytics"),
        _make_posting(6, company="Beta Analytics"),
        _make_posting(7, company="Gamma Data"),
        _make_posting(8, company=None),
    ]

    metrics = calculate_demand_metrics(postings, reference_date=REF_UTC)

    assert metrics.unique_employers_count == 4
    assert metrics.top_employers[0]["posting_count"] == 3
    assert metrics.top_employers[1]["posting_count"] == 2
    # Top 3 employers account for 3 + 2 + 1 = 6 out of 8 total postings = 75.0%
    assert metrics.employer_concentration_top3_pct == 75.0


# ---------------------------------------------------------------------------
# Compensation Analysis (Tests T - AH)
# ---------------------------------------------------------------------------


def test_t_u_v_salary_disclosure_predicted_separation_and_unknown_provenance() -> None:
    """Tests T, U, V: Separates employer-disclosed, Adzuna-predicted, unknown provenance, and no salary."""
    postings = [
        # 2 employer-disclosed comparable annual INR postings
        _make_posting(
            1, salary_min=1000000, salary_max=1400000, salary_currency="INR",
            salary_period=SalaryPeriod.ANNUAL, salary_is_predicted=False,
        ),
        _make_posting(
            2, salary_min=1400000, salary_max=1800000, salary_currency="INR",
            salary_period=SalaryPeriod.ANNUAL, salary_is_predicted=False,
        ),
        # 1 Adzuna-predicted salary — must NOT count as employer-disclosed or enter median
        _make_posting(
            3, salary_min=5000000, salary_max=6000000, salary_currency="INR",
            salary_period=SalaryPeriod.ANNUAL, salary_is_predicted=True,
        ),
        # 1 unknown provenance (salary_is_predicted=None) — must NOT be assumed employer-disclosed
        _make_posting(
            4, salary_min=9000000, salary_max=10000000, salary_currency="INR",
            salary_period=SalaryPeriod.ANNUAL, salary_is_predicted=None,
        ),
        # 1 posting with no salary
        _make_posting(5),
    ]

    comp = calculate_compensation_metrics(postings, requested_currency="INR")

    assert comp.total_postings == 5
    assert comp.employer_disclosed_count == 2
    assert comp.disclosed_count == 2
    assert comp.predicted_salary_count == 1
    assert comp.unknown_provenance_count == 1
    assert comp.no_salary_count == 1
    # Disclosure rate denominator is ALL 5 relevant postings: 2 / 5 * 100 = 40.0%
    assert comp.disclosure_rate_pct == 40.0
    assert comp.valid_comparable_count == 2
    assert comp.excluded_predicted_count == 1
    assert comp.excluded_unknown_provenance_count == 1
    # Midpoints are 1,200,000 and 1,600,000 -> median = 1,400,000
    assert comp.median_salary == 1400000.0


def test_w_x_ab_ac_exclusions_for_unknown_currency_period_mixed_currency_and_incomplete_ranges() -> None:
    """Tests W, X, AB, AC: Excludes unknown currency, unknown period, mismatched currency, and single-endpoint ranges."""
    postings = [
        # Valid USD annual
        _make_posting(
            1, salary_min=100000, salary_max=120000, salary_currency="USD",
            salary_period=SalaryPeriod.ANNUAL, salary_is_predicted=False,
        ),
        # Unknown currency (None)
        _make_posting(
            2, salary_min=100000, salary_max=120000, salary_currency=None,
            salary_period=SalaryPeriod.ANNUAL, salary_is_predicted=False,
        ),
        # Incompatible currency (EUR when USD requested — NO invented FX conversion)
        _make_posting(
            3, salary_min=90000, salary_max=110000, salary_currency="EUR",
            salary_period=SalaryPeriod.ANNUAL, salary_is_predicted=False,
        ),
        # Unknown period (None)
        _make_posting(
            4, salary_min=100000, salary_max=120000, salary_currency="USD",
            salary_period=None, salary_is_predicted=False,
        ),
        # Incomplete range (only salary_min present, salary_max is None)
        _make_posting(
            5, salary_min=100000, salary_max=None, salary_currency="USD",
            salary_period=SalaryPeriod.ANNUAL, salary_is_predicted=False,
        ),
    ]

    comp = calculate_compensation_metrics(postings, requested_currency="USD")

    assert comp.reporting_currency == "USD"
    assert comp.employer_disclosed_count == 5
    assert comp.valid_comparable_count == 1
    assert comp.excluded_unknown_currency_count == 1
    assert comp.excluded_incompatible_currency_count == 1
    assert comp.excluded_unknown_period_count == 1
    assert comp.incomplete_range_count == 1
    assert comp.median_salary == 110000.0
    assert any("currency" in n.lower() for n in comp.normalization_notes)


def test_y_z_aa_monthly_weekly_and_hourly_annualization_with_configured_assumptions() -> None:
    """Tests Y, Z, AA: Monthly x12, Weekly x52, Hourly x(hours_per_work_week * work_weeks_per_year)."""
    postings = [
        # Monthly: 5,000 - 7,000 -> midpoint 6,000 * 12 = 72,000
        _make_posting(
            1, salary_min=5000, salary_max=7000, salary_currency="USD",
            salary_period=SalaryPeriod.MONTHLY, salary_is_predicted=False,
        ),
        # Weekly: 1,500 - 2,500 -> midpoint 2,000 * 52 = 104,000
        _make_posting(
            2, salary_min=1500, salary_max=2500, salary_currency="USD",
            salary_period=SalaryPeriod.WEEKLY, salary_is_predicted=False,
        ),
        # Hourly: 40 - 60 -> midpoint 50 * (35 * 50) = 50 * 1750 = 87,500
        _make_posting(
            3, salary_min=40, salary_max=60, salary_currency="USD",
            salary_period=SalaryPeriod.HOURLY, salary_is_predicted=False,
        ),
    ]

    comp = calculate_compensation_metrics(
        postings,
        requested_currency="USD",
        hours_per_work_week=35.0,
        work_weeks_per_year=50.0,
    )

    assert comp.valid_comparable_count == 3
    assert comp.min_salary == 72000.0
    assert comp.median_salary == 87500.0
    assert comp.max_salary == 104000.0
    assert any("35" in a and "50" in a for a in comp.assumptions)


def test_ad_ae_af_ag_exact_percentiles_and_middle_50_range() -> None:
    """Tests AD, AE, AF, AG: Exact Type-7 linear interpolation for p25, median (p50), p75, and middle 50%."""
    assert linear_percentile([100.0, 200.0, 300.0, 400.0, 500.0], 25) == 200.0
    assert linear_percentile([100.0, 200.0, 300.0, 400.0, 500.0], 50) == 300.0
    assert linear_percentile([100.0, 200.0, 300.0, 400.0, 500.0], 75) == 400.0

    postings = [
        _make_posting(
            i,
            salary_min=val - 10,
            salary_max=val + 10,
            salary_currency="USD",
            salary_period=SalaryPeriod.ANNUAL,
            salary_is_predicted=False,
        )
        for i, val in enumerate([100.0, 200.0, 300.0, 400.0, 500.0], start=1)
    ]

    comp = calculate_compensation_metrics(postings, requested_currency="USD")

    assert comp.valid_comparable_count == 5
    assert comp.min_salary == 100.0
    assert comp.p25_salary == 200.0
    assert comp.median_salary == 300.0
    assert comp.p75_salary == 400.0
    assert comp.max_salary == 500.0
    assert comp.middle_50_range == [200.0, 400.0]


def test_ah_no_salary_observations_returns_null_stats_with_explanation() -> None:
    """Test AH: Zero comparable salary observations returns None stats and clear explanation."""
    postings = [_make_posting(1), _make_posting(2), _make_posting(3)]
    comp = calculate_compensation_metrics(postings, requested_currency="USD")

    assert comp.valid_comparable_count == 0
    assert comp.min_salary is None
    assert comp.p25_salary is None
    assert comp.median_salary is None
    assert comp.p75_salary is None
    assert comp.max_salary is None
    assert comp.middle_50_range is None
    assert comp.disclosure_rate_pct == 0.0
    assert comp.normalization_notes


# ---------------------------------------------------------------------------
# Skill Normalization & Counting (Tests AK - AP)
# ---------------------------------------------------------------------------


def test_ak_al_am_an_skill_alias_normalization_and_distinct_skills() -> None:
    """Tests AK, AL, AM, AN: Alias merging for Postgres/NodeJS/Java Script; React != React Native."""
    assert normalize_skill_name("Postgres") == "PostgreSQL"
    assert normalize_skill_name("postgresql") == "PostgreSQL"
    assert normalize_skill_name("NodeJS") == "Node.js"
    assert normalize_skill_name("node js") == "Node.js"
    assert normalize_skill_name("Java Script") == "JavaScript"
    assert normalize_skill_name("k8s") == "Kubernetes"

    # Must NEVER merge genuinely different skills
    assert normalize_skill_name("React") == "React"
    assert normalize_skill_name("React Native") == "React Native"
    assert normalize_skill_name("React") != normalize_skill_name("React Native")
    assert normalize_skill_name("Python") != normalize_skill_name("PyTorch")


def test_ao_ap_skill_counted_once_per_posting_and_exact_frequency_calculation() -> None:
    """Tests AO & AP: Duplicate mentions in one posting count once; denominator is total_postings."""
    postings = [_make_posting(1), _make_posting(2), _make_posting(3), _make_posting(4)]
    batch = BatchAnalysisResult(
        batch_id="b-1",
        batch_index=0,
        posting_ids=[p.posting_id for p in postings],
        posting_count=4,
        status="completed",
        extracted_skills=[
            # Python repeated 4 times and Postgres/PostgreSQL both present in same posting
            PostingSkillExtraction(
                posting_id="test-post-0001",
                skills=["Python", "python", "PYTHON", "Postgres", "PostgreSQL"],
            ),
            PostingSkillExtraction(
                posting_id="test-post-0002",
                skills=["Python", "NodeJS"],
            ),
            PostingSkillExtraction(
                posting_id="test-post-0003",
                skills=["Node.js", "React"],
            ),
            PostingSkillExtraction(
                posting_id="test-post-0004",
                skills=["React Native"],
            ),
        ],
    )

    skills, coverage, warnings = aggregate_skills(postings, [batch])
    by_name = {s.skill: s for s in skills}

    assert coverage == 100.0
    assert warnings == []
    assert by_name["Python"].posting_count == 2
    assert by_name["Python"].percentage == 50.0
    assert by_name["Python"].evidence_ids == ["test-post-0001", "test-post-0002"]
    assert by_name["PostgreSQL"].posting_count == 1
    assert by_name["PostgreSQL"].percentage == 25.0
    assert by_name["Node.js"].posting_count == 2
    assert by_name["Node.js"].percentage == 50.0
    assert by_name["React"].posting_count == 1
    assert by_name["React Native"].posting_count == 1


# ---------------------------------------------------------------------------
# Confidence Engine, Hiring Outlook & Limitations (Tests AT - AZ)
# ---------------------------------------------------------------------------


def test_at_au_av_aw_confidence_levels_and_insight_specific_support_count() -> None:
    """Tests AT, AU, AV, AW: High (>=30 & >=80% cov), Medium (10-29), Low (<10), and per-insight counts."""
    assert evaluate_confidence(35, coverage_pct=100.0) == ConfidenceLevel.HIGH
    assert evaluate_confidence(30, coverage_pct=80.0) == ConfidenceLevel.HIGH
    # >=30 downgraded to Medium when coverage < 80%
    assert evaluate_confidence(35, coverage_pct=60.0) == ConfidenceLevel.MEDIUM
    assert evaluate_confidence(15, coverage_pct=100.0) == ConfidenceLevel.MEDIUM
    assert evaluate_confidence(10, coverage_pct=100.0) == ConfidenceLevel.MEDIUM
    assert evaluate_confidence(9, coverage_pct=100.0) == ConfidenceLevel.LOW
    assert evaluate_confidence(0, coverage_pct=100.0) == ConfidenceLevel.LOW

    # Test AW: 40 total postings, but only 8 comparable salaries -> Demand is High, Compensation is Low!
    postings = [
        _make_posting(
            i,
            company=f"Employer {i}",
            salary_min=100000 if i <= 8 else None,
            salary_max=120000 if i <= 8 else None,
            salary_currency="USD" if i <= 8 else None,
            salary_period=SalaryPeriod.ANNUAL if i <= 8 else None,
            salary_is_predicted=False if i <= 8 else None,
        )
        for i in range(1, 41)
    ]
    demand = calculate_demand_metrics(postings, reference_date=REF_UTC)
    comp = calculate_compensation_metrics(postings, requested_currency="USD")
    skill_list = [
        SkillFrequency(
            skill="SQL",
            posting_count=32,
            total_postings=40,
            analyzed_postings_count=40,
            percentage=80.0,
            confidence=ConfidenceLevel.HIGH.value,
            evidence_ids=[p.posting_id for p in postings[:32]],
        ),
        SkillFrequency(
            skill="dbt",
            posting_count=6,
            total_postings=40,
            analyzed_postings_count=40,
            percentage=15.0,
            confidence=ConfidenceLevel.LOW.value,
            evidence_ids=[p.posting_id for p in postings[:6]],
        ),
    ]

    candidates = build_insight_candidates(
        demand=demand,
        compensation=comp,
        skills=skill_list,
        skill_coverage_pct=100.0,
        all_posting_ids=[p.posting_id for p in postings],
        settings=Settings(_env_file=None),
    )

    demand_c = next(c for c in candidates if c.category == "demand")
    comp_c = next(c for c in candidates if c.category == "compensation")
    skill_cs = [c for c in candidates if c.category == "skills"]

    assert demand_c.confidence == ConfidenceLevel.HIGH.value
    assert demand_c.supporting_posting_count == 40
    assert comp_c.confidence == ConfidenceLevel.LOW.value
    assert comp_c.supporting_posting_count == 8
    # Each skill insight uses its own supporting posting count (SQL=32 High, dbt=6 Low)
    assert skill_cs[0].confidence == ConfidenceLevel.HIGH.value
    assert skill_cs[0].supporting_posting_count == 32
    assert skill_cs[1].confidence == ConfidenceLevel.LOW.value
    assert skill_cs[1].supporting_posting_count == 6


def test_ax_ay_az_hiring_outlook_classification_evidence_and_missing_data_limitations() -> None:
    """Tests AX, AY, AZ: Deterministic outlook classes, posting-side caveat, and missing-data limitations."""
    # Case 1: High volume (80 postings), many employers (25), 3 core skills >= 40% -> Hard to fill
    high_postings = [_make_posting(i, company=f"Company {i % 25}") for i in range(1, 81)]
    high_demand = calculate_demand_metrics(high_postings, reference_date=REF_UTC)
    high_comp = calculate_compensation_metrics(high_postings)
    high_skills = [
        SkillFrequency(skill=name, posting_count=50, total_postings=80, analyzed_postings_count=80, percentage=62.5)
        for name in ("Python", "SQL", "AWS")
    ]
    hard_outlook = determine_hiring_outlook(
        demand=high_demand,
        compensation=high_comp,
        skills=high_skills,
        skill_coverage_pct=100.0,
    )
    assert hard_outlook.classification == HiringOutlookLevel.HARD_TO_FILL
    assert "employer" in hard_outlook.reason.lower() or "candidate" in hard_outlook.reason.lower()

    # Case 2: Low volume (5 postings), 2 employers, 0 core skills -> Favourable with weak-evidence caveat
    low_postings = [_make_posting(i, company=f"SmallCo {i % 2}", days_ago=None) for i in range(1, 6)]
    low_metrics = aggregate_market_analysis(
        postings=low_postings,
        batch_results=[],
        reference_date=REF_UTC,
    )
    assert low_metrics.hiring_outlook is not None
    assert low_metrics.hiring_outlook["classification"] == HiringOutlookLevel.FAVOURABLE.value
    assert any("missing publication dates" in lim.lower() for lim in low_metrics.limitations)
    assert any("employer-disclosed salary" in lim.lower() for lim in low_metrics.limitations)


def test_us1_live_shaped_adzuna_normalization_feeds_compensation_percentiles() -> None:
    """T006: Live-shaped Adzuna postings normalized via normalize_adzuna_job compute accurate percentiles."""
    raw_items = [
        make_adzuna_raw_job(
            job_id="comp-1",
            title="Data Analyst",
            location="Austin, Texas",
            description="Salary 80,000 - 100,000 per year.",
            salary_min=80000.0,
            salary_max=100000.0,
            salary_is_predicted=0,
        ),
        make_adzuna_raw_job(
            job_id="comp-2",
            title="Senior Data Analyst",
            location="Austin, Texas",
            description="Pay: 9,000 - 11,000 per month.",
            salary_min=9000.0,
            salary_max=11000.0,
            salary_is_predicted=0,
        ),
        make_adzuna_raw_job(
            job_id="comp-3",
            title="Contract Data Analyst",
            location="Austin, Texas",
            description="Hourly rate 50 - 70 per hour.",
            salary_min=50.0,
            salary_max=70.0,
            salary_is_predicted=0,
        ),
        make_adzuna_raw_job(
            job_id="comp-unstated",
            title="Data Analyst",
            location="Austin, Texas",
            description="Analyze SQL metrics and KPIs.",
            salary_min=95000.0,
            salary_max=115000.0,
            salary_is_predicted=0,
        ),
        make_adzuna_raw_job(
            job_id="comp-predicted",
            title="Data Analyst",
            location="Austin, Texas",
            description="100,000 per annum",
            salary_min=100000.0,
            salary_max=100000.0,
            salary_is_predicted=1,
        ),
    ]
    postings = [normalize_adzuna_job(raw, country="us")[0] for raw in raw_items]
    postings = [p for p in postings if p is not None]

    # Midpoints: 90,000 (annual), 120,000 (monthly * 12), 124,800 (60/hr * 2080)
    comp = calculate_compensation_metrics(postings)
    assert comp.reporting_currency == "USD"
    assert comp.valid_comparable_count == 3
    assert comp.excluded_unknown_period_count == 1
    assert comp.excluded_predicted_count == 1
    assert comp.p25_salary == 105000.0
    assert comp.median_salary == 120000.0
    assert comp.p75_salary == 122400.0


def test_t018_hiring_outlook_thresholds_clean_without_unused_fields() -> None:
    """T018: HiringOutlookThresholds has no unused low_disclosure_pct and keeps [0..5] demand scoring."""
    thresholds = HiringOutlookThresholds()
    assert not hasattr(thresholds, "low_disclosure_pct")
    assert thresholds.min_evidence_postings == 10
    assert thresholds.high_demand_postings == 40


def test_skill_aliases_and_case_insensitive_merging() -> None:
    """Fix 2: AI/Agile/Analytics/C/C++ aliases and case-insensitive merging in aggregate_skills."""
    assert normalize_skill_name("ai") == "AI"
    assert normalize_skill_name("Artificial Intelligence") == "AI"
    assert normalize_skill_name("agile") == "Agile"
    assert normalize_skill_name("analytics") == "Analytics"
    assert normalize_skill_name("Analytics") == "Analytics"
    assert normalize_skill_name("c/c++") == "C/C++"

    postings = [_make_posting(1), _make_posting(2), _make_posting(3)]
    batch = BatchAnalysisResult(
        batch_id="b-case",
        batch_index=0,
        posting_ids=[p.posting_id for p in postings],
        posting_count=3,
        status="completed",
        extracted_skills=[
            PostingSkillExtraction(
                posting_id="test-post-0001",
                skills=["artificial intelligence", "analytics", "databricks", "c/c++"],
            ),
            PostingSkillExtraction(
                posting_id="test-post-0002",
                skills=["AI", "Analytics", "Databricks", "agile"],
            ),
            PostingSkillExtraction(
                posting_id="test-post-0003",
                skills=["databricks", "Databricks"],
            ),
        ],
    )

    skills, _, warnings = aggregate_skills(postings, [batch])
    assert warnings == []
    by_name = {s.skill: s for s in skills}
    assert "databricks" not in by_name
    assert "analytics" not in by_name
    assert by_name["Databricks"].posting_count == 3
    assert by_name["AI"].posting_count == 2
    assert by_name["Analytics"].posting_count == 2
    assert by_name["Agile"].posting_count == 1
    assert by_name["C/C++"].posting_count == 1
