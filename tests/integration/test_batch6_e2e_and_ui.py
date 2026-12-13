"""Batch 6 integration tests for Glass-Box Trace API/UI, Clickable Evidence Provenance, and E2E workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.job_search.adzuna_client import AdzunaFetchResult, resolve_adzuna_country
from app.services.memory.store import create_preference_store
from tests.fixtures.fake_jobs_client import FakeJobsAPIClient, make_adzuna_raw_job
from tests.fixtures.stub_llm import StubScoutLLMClient


def _sample_raw_jobs(prefix: str, role: str, location: str, count: int = 8) -> list[dict[str, Any]]:
    return [
        make_adzuna_raw_job(
            job_id=f"{prefix}_job_{i}",
            title=f"Senior {role}" if i % 2 == 0 else role,
            company=f"Company {i % 3}",
            location=location,
            description=f"Looking for {role} with Python, SQL, and Tableau experience.",
            days_ago=i + 1,
            salary_min=1000000.0,
            salary_max=1400000.0,
            salary_is_predicted=0,
        )
        for i in range(count)
    ]


def _make_fake_jobs_client(raw_jobs: list[dict[str, Any]]) -> FakeJobsAPIClient:
    def _handler(
        *,
        query: str,
        location: str,
        date_range_days: int = 30,
        max_results: int = 50,
        country: str | None = None,
    ) -> AdzunaFetchResult:
        return AdzunaFetchResult(
            query=query,
            location=location,
            country=resolve_adzuna_country(location, explicit_country=country),
            pages_fetched=1,
            total_available_count=len(raw_jobs),
            http_retries_used=0,
            raw_jobs=list(raw_jobs),
            warnings=[],
            partial_failure=False,
        )

    return FakeJobsAPIClient(custom_handler=_handler)


def _build_test_client(db_path: Path, raw_jobs: list[dict[str, Any]]) -> TestClient:
    settings = Settings(
        _env_file=None,
        app_env="test",
        database_path=str(db_path),
        min_relevant_postings=5,
        analysis_batch_size=50,
    )
    app = create_app(
        settings=settings,
        llm_client=StubScoutLLMClient(),
        jobs_client=_make_fake_jobs_client(raw_jobs),
        store=create_preference_store(),
    )
    return TestClient(app)


def test_t_v_w_x_y_ag_ah_clear_request_trace_and_run_scoped_evidence(tmp_path: Path) -> None:
    """Tests T, V, W, X, Y, AG, AH: Clear request (Data Analyst, Bangalore) produces real Glass-Box trace,
    run-scoped batch evidence filtering, and downloadable JSON & Markdown briefs."""
    shared_db = tmp_path / "batch6_e2e.db"
    jobs_run1 = _sample_raw_jobs("r1", "Data Analyst", "Bangalore, Karnataka", count=8)
    client = _build_test_client(shared_db, jobs_run1)

    # 1. Start clear request -> skips clarification, pauses at search_plan_approval
    r_start = client.post(
        "/api/runs",
        json={"role": "Data Analyst", "location": "Bangalore", "currency": "INR"},
    )
    assert r_start.status_code == 201
    start_body = r_start.json()
    run1_id = start_body["run_id"]
    assert start_body["interruption_type"] == "search_plan_approval"

    # 2. Approve search plan -> completes full pipeline
    r_done = client.post(f"/api/runs/{run1_id}/search-plan", json={"action": "approve"})
    assert r_done.status_code == 200
    done_body = r_done.json()
    assert done_body["market_brief_available"] is True

    # 3. Verify GET /api/runs/{run_id}/trace returns real chronological LangGraph events
    trace_res = client.get(f"/api/runs/{run1_id}/trace")
    assert trace_res.status_code == 200
    trace_events = trace_res.json()
    assert len(trace_events) >= 8
    node_names = [e["node_name"] for e in trace_events]
    event_types = [e["event_type"] for e in trace_events]
    assert "interrupt_requested" in event_types
    assert "interrupt_resumed" in event_types
    assert "synthesize_brief" in node_names
    assert "render_and_persist_report" in node_names
    seqs = [e["sequence"] for e in trace_events]
    assert seqs == sorted(seqs) and len(seqs) == len(set(seqs))

    # 4. Verify batch evidence filtering returns ONLY requested posting_ids
    brief = client.get(f"/api/runs/{run1_id}/brief").json()
    target_ids = brief["insights"][0]["evidence_ids"][:2]
    assert len(target_ids) >= 1
    ev_res = client.get(f"/api/runs/{run1_id}/evidence", params={"posting_ids": ",".join(target_ids)})
    assert ev_res.status_code == 200
    ev_postings = ev_res.json()
    assert [p["posting_id"] for p in ev_postings] == target_ids

    # 5. Verify strict run-scoped isolation on the SAME SQLite database: run2 cannot read run1's posting IDs
    jobs_run2 = _sample_raw_jobs("r2", "Data Analyst", "Bangalore, Karnataka", count=6)
    client2 = _build_test_client(shared_db, jobs_run2)
    r2_start = client2.post("/api/runs", json={"role": "Data Analyst", "location": "Bangalore", "currency": "INR"})
    run2_id = r2_start.json()["run_id"]
    client2.post(f"/api/runs/{run2_id}/search-plan", json={"action": "approve"})

    cross_ev = client2.get(f"/api/runs/{run2_id}/evidence", params={"posting_ids": ",".join(target_ids)})
    assert cross_ev.status_code == 200
    assert cross_ev.json() == []  # Never leaks postings from run1

    # 6. Verify JSON & Markdown downloads
    dl_json = client.get(f"/api/runs/{run1_id}/brief/download", params={"format": "json"})
    assert dl_json.status_code == 200
    assert "attachment" in dl_json.headers.get("content-disposition", "")
    dl_md = client.get(f"/api/runs/{run1_id}/brief/download", params={"format": "markdown"})
    assert dl_md.status_code == 200
    assert "Data Analyst" in dl_md.text


def test_z_aa_ab_ambiguous_request_same_thread_resumption_and_trace(tmp_path: Path) -> None:
    """Tests Z, AA, AB: Ambiguous request (Engineer, Texas) pauses at clarification interrupt,
    resumes on the exact same thread_id, pauses at search-plan approval, and records both interrupts in trace."""
    jobs = _sample_raw_jobs("tx", "Software Engineer", "Austin, Texas", count=8)
    client = _build_test_client(tmp_path / "batch6_ambiguous.db", jobs)

    r1 = client.post("/api/runs", json={"role": "Engineer", "location": "Texas", "currency": "USD"})
    assert r1.status_code == 201
    b1 = r1.json()
    run_id = b1["run_id"]
    assert b1["interruption_type"] == "clarification"
    assert len(b1["clarification_questions"]) >= 1

    # Resume same thread with answers
    answers = ["Software Engineer", "Austin, Texas"][: len(b1["clarification_questions"])]
    r2 = client.post(f"/api/runs/{run_id}/clarification", json={"answers": answers})
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["run_id"] == run_id
    assert b2["interruption_type"] == "search_plan_approval"

    # Approve plan on same thread
    r3 = client.post(f"/api/runs/{run_id}/search-plan", json={"action": "approve"})
    assert r3.status_code == 200
    b3 = r3.json()
    assert b3["run_id"] == run_id
    assert b3["market_brief_available"] is True

    # Trace contains both interrupts and both resumptions on the same thread_id
    trace = client.get(f"/api/runs/{run_id}/trace").json()
    assert all(ev["thread_id"] == run_id for ev in trace)
    interrupt_events = [ev for ev in trace if ev["event_type"] == "interrupt_requested"]
    resume_events = [ev for ev in trace if ev["event_type"] == "interrupt_resumed"]
    assert len(interrupt_events) == 2
    assert len(resume_events) == 2

    # T047: RunNotes preserves asked clarification questions even after assess_clarity reassessment
    brief_ambig = client.get(f"/api/runs/{run_id}/brief").json()
    assert brief_ambig["run_notes"]["questions_asked"] == b1["clarification_questions"]
    assert brief_ambig["run_notes"]["answers_received"] == answers


def test_u_v_aj_ak_trace_ui_clickable_evidence_and_credential_free_startup(tmp_path: Path) -> None:
    """Tests U, V, AJ, AK: App starts cleanly with zero API credentials, /health returns 200,
    and served HTML/CSS/JS expose the collapsible Glass-Box trace panel and clickable evidence badges."""
    settings = Settings(_env_file=None, app_env="test", database_path=str(tmp_path / "no_creds.db"))
    app = create_app(settings=settings)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    html = client.get("/").text
    assert 'id="brief-trace-panel"' in html
    assert 'id="brief-trace-details"' in html
    assert 'id="brief-trace-list"' in html
    assert 'id="evidence-inspector-list"' in html

    css = client.get("/static/css/styles.css").text
    assert ".trace-timeline" in css
    assert ".evidence-trigger-btn" in css
    assert ".evidence-posting-card" in css

    js = client.get("/static/js/app.js").text
    assert "inspectEvidenceSet" in js
    assert "renderGlassBoxTrace" in js
    assert "/trace" in js
    assert 'rel = "noopener noreferrer"' in js
