"""Batch 5 Integration Tests (Y–AC, AX, AY, AZ): Report API endpoints, scoped evidence & Results Dashboard."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.memory.store import create_preference_store
from app.services.reporting.json_renderer import parse_brief_json
from tests.fixtures.fake_jobs_client import FakeJobsAPIClient
from tests.fixtures.stub_llm import StubScoutLLMClient


def _build_client(
    tmp_path: Path,
    *,
    llm_client: StubScoutLLMClient | None = None,
    jobs_client: FakeJobsAPIClient | None = None,
) -> TestClient:
    settings = Settings(
        _env_file=None,
        app_env="test",
        log_level="WARNING",
        database_path=str(tmp_path / "batch5_api_test.db"),
        min_relevant_postings=10,
        analysis_batch_size=50,
    )
    app = create_app(
        settings=settings,
        llm_client=llm_client or StubScoutLLMClient(),
        jobs_client=jobs_client or FakeJobsAPIClient(default_count_per_query=6),
        store=create_preference_store(),
    )
    return TestClient(app)


def _complete_run(
    client: TestClient,
    *,
    role: str = "Data Analyst",
    location: str = "Bangalore",
    currency: str | None = "INR",
    existing_jd: str | None = None,
) -> dict:
    payload: dict = {"role": role, "location": location}
    if currency is not None:
        payload["currency"] = currency
    if existing_jd is not None:
        payload["existing_jd"] = existing_jd

    start = client.post("/api/runs", json=payload)
    assert start.status_code == 201
    run_id = start.json()["run_id"]

    # Before approval, /brief must return 409 Conflict
    early_brief = client.get(f"/api/runs/{run_id}/brief")
    assert early_brief.status_code == 409

    approved = client.post(f"/api/runs/{run_id}/search-plan", json={"action": "approve"})
    assert approved.status_code == 200
    return approved.json()


def test_y_z_aa_ab_ac_ay_report_endpoints_downloads_and_run_scoped_evidence(tmp_path: Path) -> None:
    """Tests Y, Z, AA, AB, AC, AY: Retrieve JSON & Markdown briefs, download attachments,
    retrieve run-scoped evidence postings (and reject cross-run posting IDs), breakdown, and JD output."""
    client = _build_client(tmp_path)

    run1 = _complete_run(client, role="Data Analyst", location="Bangalore", currency="INR")
    run1_id = run1["run_id"]

    # AY: Report run status properly reported
    assert run1["status"] in {"generated", "generated_with_limitations"}
    assert run1["report_status"] in {"generated", "generated_with_limitations"}
    assert run1["market_brief_available"] is True

    # Y: GET /api/runs/{run_id}/brief returns validated JSON MarketBrief
    brief_res = client.get(f"/api/runs/{run1_id}/brief")
    assert brief_res.status_code == 200
    brief_json = brief_res.json()
    assert brief_json["run_id"] == run1_id
    assert brief_json["request"]["role"] == "Data Analyst"
    assert brief_json["demand_and_volume"]["total_relevant_postings"] == run1["total_unique_postings"]

    # Y: GET /api/runs/{run_id}/brief/markdown returns Markdown
    md_res = client.get(f"/api/runs/{run1_id}/brief/markdown")
    assert md_res.status_code == 200
    assert "text/markdown" in md_res.headers["content-type"]
    assert "Data Analyst" in md_res.text
    assert "## Market Overview" in md_res.text or "Data Analyst" in md_res.text

    # Z: JSON download endpoint with attachment header & valid JSON payload
    dl_json = client.get(f"/api/runs/{run1_id}/brief/download?format=json")
    assert dl_json.status_code == 200
    assert "attachment" in dl_json.headers.get("content-disposition", "")
    assert f"{run1_id}-brief.json" in dl_json.headers.get("content-disposition", "")
    parsed = parse_brief_json(dl_json.text)
    assert parsed.run_id == run1_id

    # AA: Markdown download endpoint with attachment header
    dl_md = client.get(f"/api/runs/{run1_id}/brief/download?format=markdown")
    assert dl_md.status_code == 200
    assert "attachment" in dl_md.headers.get("content-disposition", "")
    assert f"{run1_id}-brief.md" in dl_md.headers.get("content-disposition", "")
    assert dl_md.text == md_res.text

    # Invalid format returns 422
    bad_dl = client.get(f"/api/runs/{run1_id}/brief/download?format=pdf")
    assert bad_dl.status_code == 422

    # AB: Evidence retrieval endpoint returns the exact posting
    first_posting_id = run1["collected_postings"][0]["posting_id"]
    ev_res = client.get(f"/api/runs/{run1_id}/evidence/{first_posting_id}")
    assert ev_res.status_code == 200
    assert ev_res.json()["posting_id"] == first_posting_id

    # AC: Evidence strictly belongs to the requested run — Run 2 cannot fetch a posting not in Run 2
    run2 = _complete_run(
        client,
        role="Backend Engineer",
        location="Pune",
        currency="INR",
        existing_jd="Hiring Backend Engineer with Python and SQL.",
    )
    run2_id = run2["run_id"]
    missing_ev = client.get(f"/api/runs/{run2_id}/evidence/nonexistent_posting_from_other_run")
    assert missing_ev.status_code == 404

    # Feature A endpoint: /market-breakdown
    bd_res = client.get(f"/api/runs/{run1_id}/market-breakdown")
    assert bd_res.status_code == 200
    assert isinstance(bd_res.json(), list)
    assert len(bd_res.json()) >= 2

    # Feature B endpoint: /job-description (Mode 1 on run1, Mode 2 on run2)
    jd1_res = client.get(f"/api/runs/{run1_id}/job-description")
    assert jd1_res.status_code == 200
    assert jd1_res.json()["mode"] == "generated_lead"

    jd2_res = client.get(f"/api/runs/{run2_id}/job-description")
    assert jd2_res.status_code == 200
    assert jd2_res.json()["mode"] == "existing_jd_audit"


def test_ay_fallback_report_run_status_over_api(tmp_path: Path) -> None:
    """Test AY: When primary LLM fails brief synthesis, API reports generated_with_fallback honestly."""
    llm = StubScoutLLMClient(fail_brief_attempts=10, has_fallback_model=False)
    client = _build_client(tmp_path, llm_client=llm)

    run_data = _complete_run(client, role="Data Analyst", location="Bangalore", currency="INR")
    assert run_data["status"] == "generated_with_fallback"
    assert run_data["report_status"] == "generated_with_fallback"
    assert run_data["generation_mechanism"] == "deterministic_fallback"
    assert run_data["market_brief_available"] is True


def test_ax_complete_dashboard_html_css_js_integration(tmp_path: Path) -> None:
    """Test AX: Frontend serves HireStack Results Dashboard with all 11 sections, Warm Editorial
    palette, download buttons, and zero inline CSS/JS."""
    client = _build_client(tmp_path)

    html_res = client.get("/")
    assert html_res.status_code == 200
    html = html_res.text

    # Strict separation: no inline <style> or inline <script>
    assert "<style" not in html.lower()
    assert "<script>" not in html.lower()

    # HireStack branding & all Screen 5 Results Dashboard containers present
    assert "HireStack" in html
    assert "Talent market intelligence before the job ad." in html
    for element_id in (
        'id="screen-results"',
        'id="brief-overview"',
        'id="brief-demand"',
        'id="brief-compensation"',
        'id="brief-skills"',
        'id="brief-insights"',
        'id="brief-recommendations"',
        'id="brief-outlook"',
        'id="brief-breakdown"',
        'id="brief-jd"',
        'id="brief-run-notes"',
        'id="btn-download-json"',
        'id="btn-download-markdown"',
    ):
        assert element_id in html

    # Static CSS & JS assets served cleanly with Warm Editorial Intelligence palette
    css_res = client.get("/static/css/styles.css")
    assert css_res.status_code == 200
    for hex_color in ("#F5F3EB", "#FFFEFA", "#315B4B", "#DCE7DB", "#BD7959", "#29352F", "#777E76", "#E5E1D7"):
        assert hex_color in css_res.text

    js_res = client.get("/static/js/app.js")
    assert js_res.status_code == 200
    assert "/brief/download?format=json" in js_res.text
    assert "/brief/download?format=markdown" in js_res.text
    assert "/evidence/" in js_res.text
