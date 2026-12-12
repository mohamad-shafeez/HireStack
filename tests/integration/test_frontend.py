"""Integration tests verifying the standalone HireStack frontend assets (Tests AI, AJ, and BE)."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_frontend_html_serves_with_hirestack_branding_and_zero_inline_code(
    client: TestClient,
) -> None:
    res = client.get("/")
    assert res.status_code == 200
    html = res.text

    # Branding & tagline
    assert "HireStack" in html
    assert "Talent market intelligence before the job ad." in html

    # All 4 screens present
    assert 'id="screen-intake"' in html
    assert 'id="screen-clarification"' in html
    assert 'id="screen-search-plan"' in html
    assert 'id="screen-status"' in html

    # Optional existing_jd field preserved for Batch 5
    assert 'name="existing_jd"' in html

    # Strict separation: no inline <style> blocks or inline script bodies
    assert "<style" not in html.lower()
    assert 'href="/static/css/styles.css"' in html
    assert 'src="/static/js/app.js"' in html


def test_frontend_ai_search_status_and_metrics_elements(client: TestClient) -> None:
    """Test AI: Frontend displays genuine search status, metrics, and executed queries."""
    html = client.get("/").text
    assert 'id="search-metrics-panel"' in html
    assert 'id="search-metrics-dl"' in html
    assert 'id="executed-queries-line"' in html
    assert 'data-step="searching"' in html
    assert 'data-step="deduping"' in html

    js = client.get("/static/js/app.js").text
    for expected_status in (
        "search_completed",
        "search_completed_with_limitations",
        "search_failed",
        "searching_jobs",
    ):
        assert expected_status in js


def test_frontend_aj_collected_postings_table_and_original_links(client: TestClient) -> None:
    """Test AJ: Frontend renders collected postings table with clickable original job URLs."""
    html = client.get("/").text
    assert 'id="collected-postings-panel"' in html
    assert 'id="postings-table-body"' in html
    assert 'id="postings-count-badge"' in html

    js = client.get("/static/js/app.js").text
    assert "collected_postings" in js
    assert "original_url" in js
    assert "Open Posting" in js
    assert '"_blank"' in js
    assert "noopener noreferrer" in js


def test_frontend_be_analysis_progress_integration(client: TestClient) -> None:
    """Test BE: Frontend Screen 4 exposes genuine Batch 4 parallel analysis progress elements."""
    html = client.get("/").text
    assert 'data-step="analyzing"' in html
    assert 'id="analysis-progress-panel"' in html
    assert 'id="analysis-metrics-dl"' in html
    assert 'id="analysis-outlook-line"' in html

    js = client.get("/static/js/app.js").text
    for expected_token in (
        "analysis_completed",
        "analysis_completed_with_limitations",
        "analysis_failed",
        "analysis_total_batches",
        "analysis_completed_batches",
        "analysis_failed_batches",
        "skill_extraction_coverage_pct",
        "hiring_outlook",
    ):
        assert expected_token in js


def test_frontend_css_uses_warm_editorial_palette(client: TestClient) -> None:
    res = client.get("/static/css/styles.css")
    assert res.status_code == 200
    css = res.text

    for hex_code in (
        "#F5F3EB",
        "#FFFEFA",
        "#315B4B",
        "#DCE7DB",
        "#BD7959",
        "#29352F",
        "#777E76",
        "#E5E1D7",
    ):
        assert hex_code in css


def test_frontend_js_targets_real_backend_endpoints(client: TestClient) -> None:
    res = client.get("/static/js/app.js")
    assert res.status_code == 200
    js = res.text

    assert "/api/runs" in js
    assert "/clarification" in js
    assert "/search-plan" in js
