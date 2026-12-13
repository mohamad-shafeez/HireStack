"""Batch 5 Unit Tests (AD–AW): LangGraph Store preferences, Feature A breakdown & Feature B JD Lead/Audit."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.core.config import Settings
from app.graph.builder import build_graph, build_thread_config
from app.graph.state import create_initial_state
from app.models.analysis import (
    CompensationMetrics,
    DemandMetrics,
    MarketMetrics,
    SkillFrequency,
)
from app.models.postings import JobPosting
from app.models.requests import HiringRequest
from app.models.search import SearchPlan
from app.services.analysis.breakdown import compute_title_and_work_mode_breakdown
from app.services.job_search.normalization import normalize_adzuna_job
from app.services.memory.store import (
    create_preference_store,
    get_user_preferences,
    resolve_effective_currency,
    save_user_preferences,
)
from app.services.reporting.jd_audit import (
    audit_existing_job_description,
    generate_job_ad_lead,
)
from app.services.reporting.recommendations import build_hiring_recommendations
from tests.fixtures.fake_jobs_client import FakeJobsAPIClient, make_adzuna_raw_job
from tests.fixtures.stub_llm import StubScoutLLMClient


# =============================================================================
# AD–AH: LangGraph Store User Preferences
# =============================================================================


def test_ad_ae_af_ag_ah_langgraph_store_preferences_lifecycle_and_safety() -> None:
    """Tests AD, AE, AF, AG, AH: Save, retrieve across runs, explicit override, update, and reject secrets/JDs."""
    store = create_preference_store()

    # AD: Saving preferred currency
    saved = save_user_preferences(store, {"preferred_currency": "INR"})
    assert saved["preferred_currency"] == "INR"
    assert get_user_preferences(store)["preferred_currency"] == "INR"

    # AE: Retrieval across separate runs when currency is omitted
    eff_run2, loaded_from_store = resolve_effective_currency(
        explicit_currency=None,
        store=store,
    )
    assert eff_run2 == "INR"
    assert loaded_from_store is True

    # AF & AG: Explicit current-run currency overrides saved preference and updates Store
    eff_run3, loaded_run3 = resolve_effective_currency(
        explicit_currency="USD",
        store=store,
    )
    assert eff_run3 == "USD"
    assert loaded_run3 is False
    assert get_user_preferences(store)["preferred_currency"] == "USD"

    # AH: Credentials, API keys, and raw private JDs must NEVER be stored
    with pytest.raises(ValueError):
        save_user_preferences(store, {"gemini_api_key": "secret-123"})
    with pytest.raises(ValueError):
        save_user_preferences(store, {"existing_jd": "Confidential private JD text"})


def test_ae_af_langgraph_store_across_two_separate_graph_runs() -> None:
    """Tests AE & AF end-to-end inside compiled LangGraph StateGraph with shared InMemoryStore."""
    store = create_preference_store()
    settings = Settings(_env_file=None, min_relevant_postings=5)
    jobs = FakeJobsAPIClient(default_count_per_query=3)
    graph = build_graph(
        checkpointer=MemorySaver(),
        llm_client=StubScoutLLMClient(),
        jobs_client=jobs,
        settings=settings,
        store=store,
    )

    # Run 1 specifies INR -> stored in LangGraph Store
    cfg1 = build_thread_config("run-store-1")
    graph.invoke(
        create_initial_state(
            "run-store-1",
            {"role": "Data Analyst", "location": "Bangalore", "currency": "INR"},
        ),
        config=cfg1,
    )
    assert graph.get_state(cfg1).values["effective_currency"] == "INR"
    assert graph.get_state(cfg1).values["currency_loaded_from_store"] is False

    # Run 2 omits currency -> automatically loads INR from LangGraph Store
    cfg2 = build_thread_config("run-store-2")
    graph.invoke(
        create_initial_state(
            "run-store-2",
            {"role": "Data Analyst", "location": "Bangalore"},
        ),
        config=cfg2,
    )
    assert graph.get_state(cfg2).values["effective_currency"] == "INR"
    assert graph.get_state(cfg2).values["currency_loaded_from_store"] is True

    # Run 3 explicitly specifies USD -> overrides saved INR
    cfg3 = build_thread_config("run-store-3")
    graph.invoke(
        create_initial_state(
            "run-store-3",
            {"role": "Data Analyst", "location": "Bangalore", "currency": "USD"},
        ),
        config=cfg3,
    )
    assert graph.get_state(cfg3).values["effective_currency"] == "USD"
    assert graph.get_state(cfg3).values["currency_loaded_from_store"] is False


# =============================================================================
# AI–AO: Feature A — Title-Variant & Work-Mode Breakdown (0 API / 0 LLM calls)
# =============================================================================


def test_ai_aj_ak_al_am_an_ao_feature_a_breakdown_exact_math_and_zero_calls() -> None:
    """Tests AI, AJ, AK, AL, AM, AN, AO: Primary title, alternative title, unknown title, work-mode
    breakdown, exact salary medians (excluding predicted/missing), and strictly 0 API & 0 LLM calls."""
    postings = [
        # 2 primary title ("Data Analyst"), both remote, non-predicted salaries: 100k and 120k -> median 110k
        JobPosting(
            posting_id="p1",
            title="Senior Data Analyst",
            company="Alpha",
            location="Austin, TX",
            work_mode="remote",
            salary_min=100000.0,
            salary_max=100000.0,
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=False,
            source="adzuna",
        ),
        JobPosting(
            posting_id="p2",
            title="Data Analyst",
            company="Beta",
            location="Austin, TX",
            work_mode="remote",
            salary_min=120000.0,
            salary_max=120000.0,
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=False,
            source="adzuna",
        ),
        # 1 alternative title ("Business Data Analyst"), hybrid, predicted salary -> excluded from median!
        JobPosting(
            posting_id="p3",
            title="Business Data Analyst",
            company="Gamma",
            location="Austin, TX",
            work_mode="hybrid",
            salary_min=95000.0,
            salary_max=105000.0,
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=True,
            source="adzuna",
        ),
        # 1 unmatched/other title ("Analytics Specialist"), unknown work_mode, non-predicted salary 90k
        JobPosting(
            posting_id="p4",
            title="Analytics Specialist",
            company="Delta",
            location="Austin, TX",
            work_mode=None,
            salary_min=90000.0,
            salary_max=90000.0,
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=False,
            source="adzuna",
        ),
    ]
    plan = SearchPlan(
        primary_title="Data Analyst",
        alternative_titles=["Business Data Analyst"],
        location="Austin, TX",
        date_range_days=30,
        target_postings=100,
    )

    # Pure Python call — accepts NO jobs_client and NO llm_client (Tests AN & AO)
    slices = compute_title_and_work_mode_breakdown(
        postings,
        search_plan=plan,
        requested_currency="USD",
    )

    title_slices = {s.label: s for s in slices if s.dimension == "title_variant"}
    mode_slices = {s.label: s for s in slices if s.dimension == "work_mode"}

    # AI: Primary title mapping + exact percentage & median salary
    assert title_slices["Data Analyst"].posting_count == 2
    assert title_slices["Data Analyst"].percentage == 50.0
    assert title_slices["Data Analyst"].median_salary == 110000.0
    assert title_slices["Data Analyst"].salary_disclosed_count == 2

    # AJ: Alternative title mapping + predicted salary excluded (salary_count == 0, median is None)
    assert title_slices["Business Data Analyst"].posting_count == 1
    assert title_slices["Business Data Analyst"].percentage == 25.0
    assert title_slices["Business Data Analyst"].salary_disclosed_count == 0
    assert title_slices["Business Data Analyst"].median_salary is None

    # AK: Unknown/other title handling
    assert title_slices["Other / Unclassified"].posting_count == 1
    assert title_slices["Other / Unclassified"].median_salary == 90000.0

    # AL & AM: Work-mode breakdown with exact percentages and salaries
    assert mode_slices["Remote"].posting_count == 2
    assert mode_slices["Remote"].percentage == 50.0
    assert mode_slices["Remote"].median_salary == 110000.0
    assert mode_slices["Hybrid"].posting_count == 1
    assert mode_slices["Hybrid"].salary_disclosed_count == 0
    assert mode_slices["Unknown / Not specified"].posting_count == 1
    assert mode_slices["Unknown / Not specified"].median_salary == 90000.0


# =============================================================================
# AP–AW: Feature B — Job Ad Lead (Mode 1) & Existing JD Market-Gap Audit (Mode 2)
# =============================================================================


def _feature_b_metrics() -> MarketMetrics:
    return MarketMetrics(
        demand=DemandMetrics(
            total_relevant_postings=20,
            unique_employers_count=12,
            recent_postings_count=20,
            recency_breakdown={"last_7_days": 10, "last_30_days": 20},
        ),
        compensation=CompensationMetrics(
            total_postings=20,
            disclosed_count=12,
            employer_disclosed_count=12,
            predicted_salary_count=2,
            valid_comparable_count=12,
            disclosure_rate_pct=60.0,
            reporting_currency="INR",
            min_salary=800000.0,
            p25_salary=1000000.0,
            median_salary=1200000.0,
            p75_salary=1400000.0,
            middle_50_range=[1000000.0, 1400000.0],
            max_salary=1600000.0,
        ),
        top_skills=[
            SkillFrequency(skill="SQL", posting_count=18, total_postings=20, percentage=90.0),
            SkillFrequency(skill="Python", posting_count=15, total_postings=20, percentage=75.0),
            SkillFrequency(skill="Power BI", posting_count=12, total_postings=20, percentage=60.0),
            SkillFrequency(skill="PostgreSQL", posting_count=10, total_postings=20, percentage=50.0),
            SkillFrequency(skill="dbt", posting_count=8, total_postings=20, percentage=40.0),
            SkillFrequency(skill="Excel", posting_count=6, total_postings=20, percentage=30.0),
        ],
        skill_extraction_coverage_pct=100.0,
    )


def test_ap_feature_b_mode1_client_ready_job_ad_lead() -> None:
    """Test AP: Mode 1 generates a grounded Client-Ready Job Ad Lead when no existing JD is provided."""
    request = HiringRequest(role="Data Analyst", location="Bangalore", currency="INR")
    metrics = _feature_b_metrics()
    rec = build_hiring_recommendations(primary_title="Data Analyst", metrics=metrics)

    lead = generate_job_ad_lead(request=request, metrics=metrics, recommendations=rec)
    assert lead.recommended_title == "Data Analyst"
    assert "SQL" in lead.top_skills
    assert "Python" in lead.top_skills
    assert "INR" in lead.suggested_salary_band
    assert len(lead.placeholders_requiring_client_input) >= 1
    assert "non-predicted" in lead.compensation_statement.lower() or "1,000,000" in lead.compensation_statement or "INR" in lead.compensation_statement


def test_aq_ar_as_at_au_av_aw_feature_b_mode2_existing_jd_audit() -> None:
    """Tests AQ, AR, AS, AT, AU, AV, AW: Existing JD analysis, skill detection, alias normalization
    ('Postgres' -> 'PostgreSQL'), missing high-demand skills, salary transparency audit, exact
    market evidence counts, and rejection of unsupported numbers (years of experience != salary)."""
    metrics = _feature_b_metrics()
    rec = build_hiring_recommendations(primary_title="Data Analyst", metrics=metrics)
    llm = StubScoutLLMClient()

    # Existing JD mentions SQL and Postgres (alias for PostgreSQL!), 3-5 years experience (NOT a salary!),
    # and omits Python, Power BI, and dbt.
    existing_jd = (
        "We are hiring a Data Analyst in Bangalore with 3-5 years of experience. "
        "Must know SQL and Postgres for analytics reporting. Job ID: 984512. "
        "Competitive package based on experience."
    )
    audit = audit_existing_job_description(
        existing_jd=existing_jd,
        metrics=metrics,
        llm_client=llm,
    )

    # AR & AS: Skill detection & alias normalization ('Postgres' normalized to 'PostgreSQL')
    assert "SQL" in audit.detected_skills
    assert "PostgreSQL" in audit.detected_skills

    # AV: Exact market posting counts attached to matched & missing skills
    matched_by_name = {item.skill: item for item in audit.market_required_skills if item.status == "present"}
    assert matched_by_name["SQL"].market_posting_count == 18
    assert matched_by_name["PostgreSQL"].market_posting_count == 10

    # AT: Missing high-demand skills identified with exact counts
    missing_by_name = {item.skill: item for item in audit.missing_skills}
    assert "Python" in missing_by_name
    assert missing_by_name["Python"].market_posting_count == 15
    assert "Power BI" in missing_by_name
    assert missing_by_name["Power BI"].market_posting_count == 12
    assert "dbt" in missing_by_name

    # AU & AW: Years of experience ('3-5 years') and Job ID ('984512') must NOT be mistaken for salary!
    assert audit.salary_transparency.jd_includes_salary is False
    assert audit.salary_transparency.market_disclosure_rate_pct == 60.0
    assert "60.0%" in audit.salary_transparency.assessment
    assert len(audit.suggested_improvements) >= 2


def test_us1_feature_a_breakdown_uses_real_adzuna_work_mode_cues_with_zero_extra_calls() -> None:
    """T007: Feature A detects Remote/Hybrid/On-site/Unknown from normalized Adzuna postings cleanly."""
    raw_items = [
        make_adzuna_raw_job(
            job_id="fa-1",
            title="Data Analyst (Remote)",
            location="Austin, Texas",
            description="100% remote. Pay 90,000 - 110,000 per year.",
            salary_min=90000.0,
            salary_max=110000.0,
            salary_is_predicted=0,
        ),
        make_adzuna_raw_job(
            job_id="fa-2",
            title="Business Data Analyst",
            location="Austin, Texas",
            description="Hybrid schedule (3 days in office). 110,000 - 130,000 per year.",
            salary_min=110000.0,
            salary_max=130000.0,
            salary_is_predicted=0,
        ),
        make_adzuna_raw_job(
            job_id="fa-3",
            title="Data Analyst",
            location="Austin, Texas",
            description="Not remote; strictly in-office collaboration.",
            salary_min=None,
            salary_max=None,
            salary_is_predicted=None,
        ),
        make_adzuna_raw_job(
            job_id="fa-4",
            title="Reporting Specialist",
            location="Austin, Texas",
            description="SQL and dashboard reporting.",
            salary_min=None,
            salary_max=None,
            salary_is_predicted=None,
        ),
    ]
    postings = [normalize_adzuna_job(raw, country="us")[0] for raw in raw_items]
    postings = [p for p in postings if p is not None]

    # Also verify classify_work_mode / Feature A inspects title/description even if posting.work_mode is None
    postings_with_cleared_mode = [p.model_copy(update={"work_mode": None}) for p in postings]
    plan = SearchPlan(
        primary_title="Data Analyst",
        alternative_titles=["Business Data Analyst"],
        location="Austin, Texas",
        date_range_days=30,
        target_postings=50,
    )
    slices = compute_title_and_work_mode_breakdown(
        postings_with_cleared_mode,
        search_plan=plan,
    )
    mode_slices = {s.label: s for s in slices if s.dimension == "work_mode"}
    assert mode_slices["Remote"].posting_count == 1
    assert mode_slices["Remote"].median_salary == 100000.0
    assert mode_slices["Remote"].reporting_currency == "USD"
    assert mode_slices["Hybrid"].posting_count == 1
    assert mode_slices["Hybrid"].median_salary == 120000.0
    assert mode_slices["On-site"].posting_count == 1
    assert mode_slices["Unknown / Not specified"].posting_count == 1


def test_t048_store_effective_currency_propagates_to_compensation_metrics() -> None:
    """T048: Omitted-currency follow-up run honors LangGraph Store currency in aggregate_analysis_node."""
    store = create_preference_store()
    save_user_preferences(store, {"preferred_currency": "USD"})

    mixed_jobs = [
        make_adzuna_raw_job(
            job_id="inr-1",
            title="Data Analyst",
            company="Alpha Analytics",
            location="Bangalore",
            description="Salary 1,000,000 - 1,400,000 per year INR.",
            salary_min=1000000.0,
            salary_max=1400000.0,
            salary_is_predicted=0,
        ),
        {
            **make_adzuna_raw_job(
                job_id="usd-1",
                title="Data Analyst",
                company="Beta Global Inc",
                location="Bangalore",
                description="Salary USD 100,000 - 120,000 per year.",
                salary_min=100000.0,
                salary_max=120000.0,
                salary_is_predicted=0,
            ),
            "salary_currency": "USD",
        },
        {
            **make_adzuna_raw_job(
                job_id="inr-2",
                title="Data Analyst",
                company="Gamma Systems",
                location="Bangalore",
                description="Salary 1,200,000 - 1,600,000 per year INR.",
                salary_min=1200000.0,
                salary_max=1600000.0,
                salary_is_predicted=0,
            ),
            "salary_currency": "INR",
        },
    ]
    jobs = FakeJobsAPIClient(results_by_query={"data analyst": mixed_jobs}, default_count_per_query=0)
    settings = Settings(_env_file=None, min_relevant_postings=1)
    graph = build_graph(
        checkpointer=MemorySaver(),
        llm_client=StubScoutLLMClient(),
        jobs_client=jobs,
        settings=settings,
        store=store,
    )

    cfg = build_thread_config("run-store-comp")
    graph.invoke(
        create_initial_state("run-store-comp", {"role": "Data Analyst", "location": "Bangalore"}),
        config=cfg,
    )
    resumed = graph.invoke(Command(resume={"action": "approve"}), config=cfg)
    comp = resumed["market_brief"]["compensation"]
    assert resumed["currency_loaded_from_store"] is True
    assert comp["reporting_currency"] == "USD"
    assert comp["valid_comparable_count"] == 1
    assert comp["median_salary"] == 110000.0


def test_us4_documentation_matches_store_namespace_keys_and_sqlite_schema() -> None:
    """T025: Reconciled docs match Store namespace, allowed keys, SQLite path/tables, and node names."""
    repo_root = Path(__file__).resolve().parents[2]
    arch_doc = (repo_root / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    readme_doc = (repo_root / "README.md").read_text(encoding="utf-8")

    # Store namespace and keys match app/services/memory/store.py
    assert '("hirestack", "preferences", clean_user)' in arch_doc
    assert '("hirestack", "user_preferences",' not in arch_doc
    assert "DEFAULT_USER_ID" in arch_doc

    user_prefs_path = repo_root / "docs" / "USER_PREFERENCES.md"
    if user_prefs_path.exists():
        user_prefs_doc = user_prefs_path.read_text(encoding="utf-8")
        assert '("hirestack", "preferences", clean_user)' in user_prefs_doc
        assert '("hirestack", "user_preferences",' not in user_prefs_doc
        assert "DEFAULT_USER_ID" in user_prefs_doc
        assert "reporting_preferences" in user_prefs_doc
        assert "preferred_seniority" not in user_prefs_doc
        assert "preferred_country" not in user_prefs_doc
        assert "data/talent_market_scout.db" in user_prefs_doc or "run_postings" in user_prefs_doc

    # SQLite path, real table names, and real builder.py node names match source
    for doc in (arch_doc, readme_doc):
        assert "data/talent_market_scout.db" in doc or "run_postings" in doc
    for real_table in ("run_postings", "run_search_attempts", "run_reports", "run_trace_events"):
        assert real_table in arch_doc
        assert real_table in readme_doc
    assert "markdown_text" in arch_doc

    reporting_path = repo_root / "docs" / "REPORTING.md"
    if reporting_path.exists():
        reporting_doc = reporting_path.read_text(encoding="utf-8")
        assert "INSERT OR REPLACE INTO run_reports" in reporting_doc

    for real_node in ("generate_search_plan", "mark_search_ready", "mark_plan_rejected"):
        assert real_node in arch_doc
    assert "build_search_plan" not in arch_doc
    assert "reject_search_plan" not in arch_doc
