"""Unit tests for normalization, deduplication, relevance filtering, and SQLite persistence.

Covers Batch 3 Tests C, D, S, T, U, V, W, X and idempotent persistence checks.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.models.postings import JobPosting
from app.models.search import SearchAttempt, SearchPlan
from app.services.job_search.deduplication import canonicalize_url, deduplicate_postings
from app.services.job_search.normalization import (
    ADZUNA_COUNTRY_CURRENCY_MAP,
    detect_work_mode,
    extract_verified_salary_metadata,
    normalize_adzuna_job,
)
from app.services.job_search.relevance import filter_relevant_postings
from app.storage.database import DatabaseManager
from tests.fixtures.fake_jobs_client import make_adzuna_raw_job


def _make_posting(**overrides) -> JobPosting:
    now = datetime.now(timezone.utc)
    source_job_id = overrides.get("source_job_id", "job-1")
    defaults = {
        "posting_id": f"adzuna:{source_job_id}",
        "source": "adzuna",
        "source_job_id": source_job_id,
        "title": "Data Analyst",
        "company": "Acme Corp",
        "location": "Bangalore, Karnataka",
        "description": "SQL, Python, dashboards, and business reporting.",
        "posted_at": now - timedelta(days=3),
        "original_url": f"https://www.adzuna.in/land/ad/{source_job_id}",
    }
    defaults.update(overrides)
    return JobPosting(**defaults)


def test_c_and_d_normalization_maps_fields_honestly_and_handles_missing_fields() -> None:
    """Tests C & D: Maps Adzuna fields faithfully and leaves unstated fields as None."""
    raw = make_adzuna_raw_job(
        job_id="adz-555",
        title="  Senior Data Analyst  ",
        company="FinTech Labs",
        location="Bengaluru, Karnataka",
        salary_min=1200000.0,
        salary_max=1800000.0,
        salary_is_predicted=1,
        contract_type="permanent",
        contract_time="full_time",
    )
    posting, warnings = normalize_adzuna_job(raw, country="in")

    assert posting is not None
    assert posting.source == "adzuna"
    assert posting.source_job_id == "adz-555"
    assert posting.title == "Senior Data Analyst"
    assert posting.company == "FinTech Labs"
    assert posting.location == "Bengaluru, Karnataka"
    assert posting.salary_min == 1200000.0
    assert posting.salary_max == 1800000.0
    assert posting.salary_is_predicted is True
    # Verified country maps currency; unstated period and missing work mode stay None
    assert posting.salary_currency == "INR"
    assert posting.salary_period is None
    assert posting.work_mode is None
    assert posting.employment_type == "full-time, permanent"
    assert posting.original_url == "https://www.adzuna.in/land/ad/adz-555"
    assert posting.posted_at is not None and posting.posted_at.tzinfo == timezone.utc
    assert any("predicted salaries" in w.lower() for w in warnings)

    # Test D: Missing optional fields (no company, no salary, no created date)
    sparse_raw = {
        "id": "adz-sparse",
        "title": "Data Analyst",
        "description": "Analyze data.",
        "redirect_url": "https://www.adzuna.in/land/ad/adz-sparse",
    }
    sparse_posting, sparse_warnings = normalize_adzuna_job(sparse_raw)
    assert sparse_posting is not None
    assert sparse_posting.company is None
    assert sparse_posting.location is None
    assert sparse_posting.salary_min is None
    assert sparse_posting.salary_max is None
    assert sparse_posting.posted_at is None
    assert sparse_warnings == []

    # Missing required title is skipped with a warning
    broken_raw = {"id": "adz-broken", "redirect_url": "https://www.adzuna.in/land/ad/broken"}
    broken_posting, broken_warnings = normalize_adzuna_job(broken_raw)
    assert broken_posting is None
    assert len(broken_warnings) == 1


def test_s_t_u_v_conservative_deduplication_and_idempotency() -> None:
    """Tests S, T, U, V: Deduplicates by source_job_id, canonical URL, and fingerprint without merging distinct jobs."""
    assert (
        canonicalize_url("HTTPS://www.Adzuna.in/land/ad/999/?utm_source=api&utm_medium=cpc&ref=1#top")
        == "https://www.adzuna.in/land/ad/999"
    )

    p1 = _make_posting(
        source_job_id="id-100",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        original_url="https://www.adzuna.in/land/ad/100",
    )
    # Test S: Duplicate by source_job_id (even with different URL)
    p2_dup_id = _make_posting(
        source_job_id="id-100",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        original_url="https://www.adzuna.in/land/ad/100-mirror",
    )
    # Test T: Duplicate by canonical URL (different source_job_id, tracking params added)
    p3_dup_url = _make_posting(
        source_job_id="id-101",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        original_url="https://www.adzuna.in/land/ad/100?utm_source=partner&gclid=xyz#apply",
    )
    # Test U: Duplicate by normalized (title, company, location) fingerprint
    p4_dup_fp = _make_posting(
        source_job_id="id-102",
        title="data analyst!",
        company="  Acme Corp  ",
        location="Bangalore,",
        original_url="https://www.adzuna.in/land/ad/different-url-102",
    )
    # Test V: Distinct legitimate vacancies that MUST NOT be merged
    p5_distinct_company = _make_posting(
        source_job_id="id-200",
        title="Data Analyst",
        company="Beta Systems",
        location="Bangalore",
        original_url="https://www.adzuna.in/land/ad/200",
    )
    p6_distinct_seniority = _make_posting(
        source_job_id="id-201",
        title="Senior Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        original_url="https://www.adzuna.in/land/ad/201",
    )
    # Missing company: two postings with same title & location but NO company should NOT be merged
    p7_no_company_a = _make_posting(
        source_job_id="id-300",
        title="Data Analyst",
        company=None,
        location="Bangalore",
        original_url="https://www.adzuna.in/land/ad/300",
    )
    p8_no_company_b = _make_posting(
        source_job_id="id-301",
        title="Data Analyst",
        company=None,
        location="Bangalore",
        original_url="https://www.adzuna.in/land/ad/301",
    )

    result = deduplicate_postings(
        [p1, p2_dup_id, p3_dup_url, p4_dup_fp, p5_distinct_company, p6_distinct_seniority, p7_no_company_a, p8_no_company_b]
    )

    assert result.total_input == 8
    assert len(result.unique_postings) == 5
    assert result.duplicate_count == 3
    assert result.duplicate_reasons["source_job_id"] == 1
    assert result.duplicate_reasons["canonical_url"] == 1
    assert result.duplicate_reasons["title_company_location_fingerprint"] == 1

    # Idempotency: running deduplication a second time changes nothing
    second_pass = deduplicate_postings(result.unique_postings)
    assert len(second_pass.unique_postings) == len(result.unique_postings)
    assert second_pass.duplicate_count == 0


def test_w_and_x_relevance_filtering_and_rejection_tracking() -> None:
    """Tests W & X: Retains relevant postings, rejects unrelated/stale/conflicting ones with reasons."""
    plan = SearchPlan(
        primary_title="Data Analyst",
        alternative_titles=["Business Data Analyst", "Reporting Analyst"],
        location="Bangalore",
        work_mode="Remote",
        date_range_days=30,
        target_postings=50,
        search_keywords=["SQL", "Power BI"],
    )

    relevant_with_missing_optional = _make_posting(
        source_job_id="rel-1",
        title="Business Data Analyst",
        company=None,
        location=None,
        work_mode=None,
        posted_at=None,
    )
    unrelated_title = _make_posting(
        source_job_id="irr-1",
        title="Delivery Truck Driver",
        description="Drive commercial freight vehicles safely across interstate highways.",
    )
    outside_date_range = _make_posting(
        source_job_id="irr-2",
        title="Data Analyst",
        posted_at=datetime.now(timezone.utc) - timedelta(days=90),
    )
    conflicting_work_mode = _make_posting(
        source_job_id="irr-3",
        title="Data Analyst",
        work_mode="Onsite",
    )

    result = filter_relevant_postings(
        [relevant_with_missing_optional, unrelated_title, outside_date_range, conflicting_work_mode],
        plan,
    )

    assert result.fetched_count == 4
    assert len(result.retained_postings) == 1
    assert result.irrelevant_count == 3
    assert result.retained_postings[0].source_job_id == "rel-1"
    assert result.rejection_reasons.get("unrelated_role", 0) == 1
    assert result.rejection_reasons.get("outside_date_range", 0) == 1
    assert result.rejection_reasons.get("work_mode_mismatch", 0) == 1


def test_sqlite_persistence_stores_postings_and_attempts_idempotently(tmp_path: Path) -> None:
    """Verifies run_postings and run_search_attempts SQLite persistence without duplicates."""
    db = DatabaseManager(tmp_path / "batch3_persist.db")
    db.ensure_search_tables()

    postings = [
        _make_posting(source_job_id="p-1", original_url="https://www.adzuna.in/land/ad/p-1"),
        _make_posting(source_job_id="p-2", original_url="https://www.adzuna.in/land/ad/p-2"),
    ]
    # Save twice to prove idempotency
    db.save_run_postings("run-persist-1", postings)
    db.save_run_postings("run-persist-1", postings)
    loaded = db.get_run_postings("run-persist-1")
    assert len(loaded) == 2
    assert {p.source_job_id for p in loaded} == {"p-1", "p-2"}

    attempts = [
        SearchAttempt(
            attempt_number=1,
            query="Data Analyst",
            location="Bangalore",
            date_range_days=30,
            pages_fetched=2,
            results_fetched=20,
            unique_added=18,
            expansion_round=0,
            http_retries_used=1,
        )
    ]
    db.save_search_attempts("run-persist-1", attempts)
    db.save_search_attempts("run-persist-1", attempts)
    loaded_attempts = db.get_search_attempts("run-persist-1")
    assert len(loaded_attempts) == 1
    assert loaded_attempts[0].pages_fetched == 2
    assert loaded_attempts[0].http_retries_used == 1


def test_us1_adzuna_currency_mapping_explicit_periods_and_conflicts() -> None:
    """US1: Country maps verified local currency, period is explicit-only, conflicts stay None."""
    assert ADZUNA_COUNTRY_CURRENCY_MAP["in"] == "INR"
    assert ADZUNA_COUNTRY_CURRENCY_MAP["us"] == "USD"
    assert ADZUNA_COUNTRY_CURRENCY_MAP["gb"] == "GBP"

    # Explicit annual cue on US endpoint
    raw_us = make_adzuna_raw_job(
        job_id="us-1",
        title="Data Analyst",
        location="Austin, Texas",
        description="Compensation: USD 95,000 - 115,000 per annum with SQL.",
        salary_min=95000.0,
        salary_max=115000.0,
        salary_is_predicted=0,
    )
    p_us, _ = normalize_adzuna_job(raw_us, country="us")
    assert p_us is not None
    assert p_us.salary_currency == "USD"
    assert p_us.salary_period is not None and p_us.salary_period.value == "annual"
    assert p_us.salary_is_predicted is False

    # Explicit hourly/monthly/LPA cues
    curr_gb, per_hr = extract_verified_salary_metadata(
        {}, country="gb", title="Contract Analyst", description="Rate: 45 per hour.", has_salary=True
    )
    assert (curr_gb, per_hr.value if per_hr else None) == ("GBP", "hourly")

    curr_in, per_lpa = extract_verified_salary_metadata(
        {}, country="in", title="Analyst", description="Package 12-16 LPA fixed.", has_salary=True
    )
    assert (curr_in, per_lpa.value if per_lpa else None) == ("INR", "annual")

    curr_mo, per_mo = extract_verified_salary_metadata(
        {}, country="de", title="Analyst", description="Salary 5000 per month.", has_salary=True
    )
    assert (curr_mo, per_mo.value if per_mo else None) == ("EUR", "monthly")

    # Unknown country and missing salary stay None
    assert extract_verified_salary_metadata({}, country="zz", description="100k per year", has_salary=True)[0] is None
    assert extract_verified_salary_metadata({}, country="us", description="100k per year", has_salary=False) == (None, None)

    # Conflicting currency cue (USD inside India endpoint) stays None
    curr_conflict, _ = extract_verified_salary_metadata(
        {}, country="in", title="Analyst", description="Budget USD 90000 per year.", has_salary=True
    )
    assert curr_conflict is None

    # Unstated period NEVER defaults to annual; conflicting period cues stay None
    curr_unstated, per_unstated = extract_verified_salary_metadata(
        {}, country="us", title="Analyst", description="Competitive pay and SQL.", has_salary=True
    )
    assert (curr_unstated, per_unstated) == ("USD", None)

    _, per_conflict = extract_verified_salary_metadata(
        {}, country="us", title="Analyst", description="50 per hour or 100000 per year.", has_salary=True
    )
    assert per_conflict is None


def test_us1_conservative_work_mode_detection() -> None:
    """US1: Detects explicit Remote/Hybrid/On-site while respecting negations and conflicts."""
    assert detect_work_mode("Hybrid") == "Hybrid"
    assert detect_work_mode(None, title="Senior Data Analyst (Remote)", description="Work with SQL.") == "Remote"
    assert detect_work_mode(None, title="Data Analyst", description="Hybrid model: 2 days remote, 3 days in office.") == "Hybrid"
    assert detect_work_mode(None, title="Data Analyst", description="On-site role at our Austin office.") == "On-site"

    # Negations must not produce Remote
    assert detect_work_mode(None, title="Data Analyst", description="This is not remote work; local candidates only.") is None
    assert detect_work_mode(None, title="Data Analyst", description="No remote option available. On-site daily.") == "On-site"

    # Direct conflict without hybrid keyword stays None
    assert detect_work_mode(None, title="Remote Data Analyst", description="Strictly in-office role every day.") is None

    # Uninformative text stays None
    assert detect_work_mode(None, title="Data Analyst", description="SQL, Python, Power BI.") is None


def test_tool_country_resolution_forwards_verified_currency_into_normalized_postings() -> None:
    """Trusted country resolution in create_search_jobs_tool forwards into JobPosting.salary_currency."""
    import json

    from app.tools.job_search_tool import create_search_jobs_tool
    from tests.fixtures.fake_jobs_client import FakeJobsAPIClient

    jobs = FakeJobsAPIClient(
        results_by_query={
            "data analyst": [
                make_adzuna_raw_job(
                    job_id="uk-1",
                    title="Data Analyst",
                    location="Unknown Town",
                    description="Pay GBP 55,000 - 65,000 per annum.",
                    salary_min=55000.0,
                    salary_max=65000.0,
                    salary_is_predicted=0,
                )
            ]
        },
        default_count_per_query=0,
    )
    tool = create_search_jobs_tool(jobs, default_country="United Kingdom")
    res = json.loads(tool.invoke({"query": "Data Analyst", "location": "Unknown Town"}))
    assert res["status"] == "succeeded"
    assert res["country"] == "gb"
    assert res["postings"][0]["salary_currency"] == "GBP"
    assert res["postings"][0]["salary_period"] == "annual"


def test_monthly_weekly_period_patterns_ignore_non_pay_phrases() -> None:
    """Fix 1: 'monthly reporting' / 'weekly meetings' stay None; pay phrases match."""
    # Non-salary contexts must not falsely set salary_period
    _, per_reporting = extract_verified_salary_metadata(
        {},
        country="in",
        title="Data Analyst",
        description="Prepare monthly dashboards and weekly stakeholder reviews.",
        has_salary=True,
    )
    assert per_reporting is None

    # Explicit pay contexts and per-month/per-week forms still match
    _, per_mo_sal = extract_verified_salary_metadata(
        {},
        country="in",
        title="Data Analyst",
        description="Monthly salary INR 80,000.",
        has_salary=True,
    )
    assert per_mo_sal is not None and per_mo_sal.value == "monthly"

    _, per_wk_pay = extract_verified_salary_metadata(
        {},
        country="us",
        title="Data Analyst",
        description="Weekly pay USD 1,500.",
        has_salary=True,
    )
    assert per_wk_pay is not None and per_wk_pay.value == "weekly"

    _, per_slash_mo = extract_verified_salary_metadata(
        {},
        country="de",
        title="Analyst",
        description="EUR 5,000 / mo",
        has_salary=True,
    )
    assert per_slash_mo is not None and per_slash_mo.value == "monthly"

    _, per_slash_wk = extract_verified_salary_metadata(
        {},
        country="gb",
        title="Analyst",
        description="GBP 900 / wk",
        has_salary=True,
    )
    assert per_slash_wk is not None and per_slash_wk.value == "weekly"
