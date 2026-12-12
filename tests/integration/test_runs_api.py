"""Integration tests for FastAPI /api/runs endpoints and error handling (Batch 2, 3, and 4)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_api_clear_request_end_to_end(client: TestClient) -> None:
    """Test BD: Full API run-state integration through search and Batch 4 parallel analysis."""
    # 1. Start clear request
    res = client.post(
        "/api/runs",
        json={"role": "Data Analyst", "location": "Bangalore", "currency": "INR"},
    )
    assert res.status_code == 201
    data = res.json()
    run_id = data["run_id"]
    assert data["status"] == "waiting_for_search_plan_approval"
    assert data["interruption_type"] == "search_plan_approval"
    assert data["search_plan"]["primary_title"] == "Data Analyst"

    # 2. Fetch status via GET /api/runs/{run_id}
    get_res = client.get(f"/api/runs/{run_id}")
    assert get_res.status_code == 200
    assert get_res.json()["run_id"] == run_id
    assert get_res.json()["interruption_type"] == "search_plan_approval"

    # 3. Attempting clarification on a plan-approval pause must return 409
    wrong_step = client.post(
        f"/api/runs/{run_id}/clarification",
        json={"answers": ["Something"]},
    )
    assert wrong_step.status_code == 409
    assert wrong_step.json()["error_code"] == "RUN_STATE_CONFLICT"

    # 4. Approve plan -> executes Batch 3 job search + Batch 4 parallel analysis
    approve_res = client.post(
        f"/api/runs/{run_id}/search-plan",
        json={"action": "approve"},
    )
    assert approve_res.status_code == 200
    final_data = approve_res.json()
    assert final_data["run_id"] == run_id
    assert final_data["status"] in {"generated", "generated_with_limitations"}
    assert final_data["analysis_status"] in {"analysis_completed", "analysis_completed_with_limitations"}
    assert final_data["interruption_type"] is None
    assert final_data["total_unique_postings"] >= 15
    assert final_data["analysis_total_batches"] >= 1
    assert final_data["analysis_completed_batches"] == final_data["analysis_total_batches"]
    assert final_data["analysis_failed_batches"] == 0
    assert final_data["skill_extraction_coverage_pct"] == 100.0
    assert final_data["hiring_outlook"] is not None
    assert final_data["hiring_outlook"]["classification"] in {
        "Favourable",
        "Competitive",
        "Hard to fill",
    }
    assert len(final_data["collected_postings"]) == final_data["total_unique_postings"]
    assert all(p["original_url"].startswith("https://") for p in final_data["collected_postings"])

    # 5. Re-approving a completed run must return 409
    again = client.post(f"/api/runs/{run_id}/search-plan", json={"action": "approve"})
    assert again.status_code == 409


def test_api_ambiguous_request_clarify_edit_and_approve(client: TestClient) -> None:
    # 1. Start ambiguous request
    start_res = client.post(
        "/api/runs",
        json={"role": "Engineer", "location": "Texas"},
    )
    assert start_res.status_code == 201
    start_data = start_res.json()
    run_id = start_data["run_id"]
    assert start_data["status"] == "waiting_for_clarification"
    assert start_data["interruption_type"] == "clarification"
    assert len(start_data["clarification_questions"]) == 2

    # 2. Submitting wrong answer count must return 422
    bad_count = client.post(
        f"/api/runs/{run_id}/clarification",
        json={"answers": ["Only one answer"]},
    )
    assert bad_count.status_code == 422

    # 3. Submit valid clarification answers on SAME thread
    clarify_res = client.post(
        f"/api/runs/{run_id}/clarification",
        json={"answers": ["Software Engineer", "Austin, Texas"]},
    )
    assert clarify_res.status_code == 200
    clarify_data = clarify_res.json()
    assert clarify_data["run_id"] == run_id
    assert clarify_data["status"] == "waiting_for_search_plan_approval"
    assert clarify_data["interruption_type"] == "search_plan_approval"
    assert clarify_data["search_plan"]["primary_title"] == "Software Engineer"

    # 4. Submit invalid edited plan (date_range_days=0) -> 422
    bad_edit = client.post(
        f"/api/runs/{run_id}/search-plan",
        json={
            "action": "approve",
            "edited_plan": {
                "primary_title": "Software Engineer",
                "location": "Austin, Texas",
                "date_range_days": 0,
                "target_postings": 100,
            },
        },
    )
    assert bad_edit.status_code == 422

    # 5. Submit valid edited plan -> 200 analysis completed
    edit_res = client.post(
        f"/api/runs/{run_id}/search-plan",
        json={
            "action": "approve",
            "edited_plan": {
                "primary_title": "Backend Software Engineer",
                "alternative_titles": ["Platform Engineer"],
                "location": "Austin, Texas",
                "date_range_days": 21,
                "target_postings": 120,
            },
        },
    )
    assert edit_res.status_code == 200
    body = edit_res.json()
    assert body["search_plan_status"] == "edited"
    assert body["search_plan"]["primary_title"] == "Backend Software Engineer"
    assert body["status"] in {"generated", "generated_with_limitations"}
    assert body["fetched_posting_count"] > 0
    assert body["analysis_total_batches"] >= 1
    assert body["analysis_completed_batches"] == body["analysis_total_batches"]


def test_api_unknown_run_returns_404(client: TestClient) -> None:
    res = client.get("/api/runs/run_does_not_exist")
    assert res.status_code == 404
    assert res.json()["error_code"] == "RUN_NOT_FOUND"


def test_api_missing_llm_credentials_returns_503(test_settings: Settings) -> None:
    """Without an injected stub or GEMINI_API_KEY, starting a run returns safe 503."""
    app = create_app(settings=test_settings)
    unconfigured_client = TestClient(app, raise_server_exceptions=False)

    res = unconfigured_client.post(
        "/api/runs",
        json={"role": "Data Analyst", "location": "Bangalore"},
    )
    assert res.status_code == 503
    assert res.json()["error_code"] == "CONFIGURATION_ERROR"
