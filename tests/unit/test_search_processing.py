"""Unit tests for normalization, deduplication, relevance filtering, and SQLite persistence.

Covers Batch 3 Tests C, D, S, T, U, V, W, X and idempotent persistence checks.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.models.postings import JobPosting
from app.models.search import SearchAttempt, SearchPlan
from app.services.job_search.deduplication import canonicalize_url, deduplicate_postings
from app.services.job_search.normalization import normalize_adzuna_job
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
    posting, warnings = normalize_adzuna_job(raw)

    assert posting is not None
    assert posting.source == "adzuna"
    assert posting.source_job_id == "adz-555"
    assert posting.title == "Senior Data Analyst"
    assert posting.company == "FinTech Labs"
    assert posting.location == "Bengaluru, Karnataka"
    assert posting.salary_min == 1200000.0
    assert posting.salary_max == 1800000.0
    assert posting.salary_is_predicted is True
    # Honest normalization: Adzuna does not explicitly declare currency/period/work_mode
    assert posting.salary_currency is None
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
