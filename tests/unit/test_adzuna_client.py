"""Unit tests for the Adzuna Jobs API v1 adapter (Batch 3 Tests A, B, E, F, G, H, I, J, K, L, M).

All HTTP calls are intercepted offline via httpx.MockTransport and an injected no-op sleep
function. Zero live Adzuna credentials or network calls are used.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import (
    ConfigurationError,
    JobsAPIError,
    JobsAPIRateLimitError,
)
from app.services.job_search.adzuna_client import (
    AdzunaClient,
    normalize_adzuna_country_code,
    resolve_adzuna_country,
)
from tests.fixtures.fake_jobs_client import make_adzuna_raw_job


def _make_settings(**overrides: Any) -> Settings:
    base = {
        "_env_file": None,
        "adzuna_app_id": "test-app-id",
        "adzuna_app_key": "test-app-key",
        "adzuna_country": "in",
        "adzuna_results_per_page": 2,
        "adzuna_max_pages_per_query": 3,
        "adzuna_timeout_seconds": 5.0,
        "adzuna_max_http_retries": 2,
    }
    base.update(overrides)
    return Settings(**base)


def test_a_adzuna_request_construction() -> None:
    """Test A: Verifies endpoint path, country resolution, query params, and JSON accept header."""
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [make_adzuna_raw_job(job_id="101", title="Data Analyst")],
            },
        )

    client = AdzunaClient(
        _make_settings(adzuna_results_per_page=10),
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    )
    result = client.search_jobs(
        query="Data Analyst",
        location="Bangalore",
        date_range_days=14,
        max_results=10,
    )

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.method == "GET"
    assert req.url.host == "api.adzuna.com"
    assert req.url.path == "/v1/api/jobs/in/search/1"
    assert req.url.params["what"] == "Data Analyst"
    assert req.url.params["where"] == "Bangalore"
    assert req.url.params["max_days_old"] == "14"
    assert req.url.params["results_per_page"] == "10"
    assert req.url.params["app_id"] == "test-app-id"
    assert req.url.params["app_key"] == "test-app-key"
    assert req.headers.get("accept") == "application/json"
    assert result.country == "in"
    assert len(result.raw_jobs) == 1

    assert resolve_adzuna_country("Austin, Texas") == "us"
    assert resolve_adzuna_country("London, UK") == "gb"
    assert resolve_adzuna_country("Unknown City", explicit_country="ca") == "ca"


def test_b_missing_authentication_configuration_raises_configuration_error() -> None:
    """Test B: Missing ADZUNA_APP_ID or ADZUNA_APP_KEY raises ConfigurationError lazily."""
    settings = _make_settings(adzuna_app_id=None, adzuna_app_key=None)
    client = AdzunaClient(settings, sleep_fn=lambda _: None)

    with pytest.raises(ConfigurationError) as exc_info:
        client.search_jobs(query="Data Analyst", location="Bangalore")

    assert exc_info.value.error_code == "CONFIGURATION_ERROR"
    assert "ADZUNA_APP_ID" in exc_info.value.message


def test_e_pagination_across_multiple_pages_and_stops_on_short_page() -> None:
    """Test E: Fetches pages 1, 2, and 3 without repeating pages and aggregates raw jobs."""
    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        if request.url.path.endswith("/search/1"):
            return httpx.Response(
                200,
                json={
                    "count": 5,
                    "results": [
                        make_adzuna_raw_job(job_id="p1-1", title="Data Analyst 1"),
                        make_adzuna_raw_job(job_id="p1-2", title="Data Analyst 2"),
                    ],
                },
            )
        if request.url.path.endswith("/search/2"):
            return httpx.Response(
                200,
                json={
                    "count": 5,
                    "results": [
                        make_adzuna_raw_job(job_id="p2-1", title="Data Analyst 3"),
                        make_adzuna_raw_job(job_id="p2-2", title="Data Analyst 4"),
                    ],
                },
            )
        if request.url.path.endswith("/search/3"):
            return httpx.Response(
                200,
                json={
                    "count": 5,
                    "results": [
                        make_adzuna_raw_job(job_id="p3-1", title="Data Analyst 5"),
                    ],
                },
            )
        return httpx.Response(200, json={"count": 5, "results": []})

    client = AdzunaClient(
        _make_settings(adzuna_results_per_page=2, adzuna_max_pages_per_query=4),
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    )
    result = client.search_jobs(
        query="Data Analyst",
        location="Bangalore",
        date_range_days=30,
        max_results=10,
    )

    assert requested_paths == [
        "/v1/api/jobs/in/search/1",
        "/v1/api/jobs/in/search/2",
        "/v1/api/jobs/in/search/3",
    ]
    assert result.pages_fetched == 3
    assert result.total_available_count == 5
    assert [j["id"] for j in result.raw_jobs] == ["p1-1", "p1-2", "p2-1", "p2-2", "p3-1"]


def test_f_empty_api_response_handled_gracefully() -> None:
    """Test F: Empty results list returns zero postings cleanly without error."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"count": 0, "results": []})

    client = AdzunaClient(
        _make_settings(),
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    )
    result = client.search_jobs(query="Rare Quantum Role", location="Bangalore")

    assert result.pages_fetched == 1
    assert result.total_available_count == 0
    assert result.raw_jobs == []
    assert result.partial_failure is False


def test_g_malformed_json_raises_jobs_api_error() -> None:
    """Test G: Invalid JSON or unexpected response structure raises JobsAPIError."""
    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not valid json", headers={"content-type": "application/json"})

    client = AdzunaClient(
        _make_settings(),
        transport=httpx.MockTransport(bad_json_handler),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(JobsAPIError) as exc_info:
        client.search_jobs(query="Data Analyst", location="Bangalore")
    assert "malformed JSON" in exc_info.value.message

    def wrong_schema_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"count": 2, "results": "should-be-a-list"})

    client2 = AdzunaClient(
        _make_settings(),
        transport=httpx.MockTransport(wrong_schema_handler),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(JobsAPIError) as exc_info2:
        client2.search_jobs(query="Data Analyst", location="Bangalore")
    assert "unexpected response structure" in exc_info2.value.message.lower()


def test_h_and_l_authentication_and_bad_request_failures_do_not_retry() -> None:
    """Tests H & L: Permanent 401/403 (ConfigurationError) and 400 (JobsAPIError) fail with zero retries."""
    for status_code, expected_exc in (
        (401, ConfigurationError),
        (403, ConfigurationError),
        (400, JobsAPIError),
    ):
        call_count = 0

        def handler(request: httpx.Request, code: int = status_code) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            return httpx.Response(code, text="Permanent client error")

        client = AdzunaClient(
            _make_settings(adzuna_max_http_retries=3),
            transport=httpx.MockTransport(handler),
            sleep_fn=lambda _: None,
        )
        with pytest.raises(expected_exc) as exc_info:
            client.search_jobs(query="Data Analyst", location="Bangalore")

        assert call_count == 1, f"HTTP {status_code} should NOT be retried"
        assert exc_info.value.details.get("status_code") == status_code


def test_i_rate_limit_429_retries_with_retry_after_and_raises_rate_limit_error() -> None:
    """Test I: 429 honors Retry-After, retries up to limit, and succeeds or raises JobsAPIRateLimitError."""
    sleep_durations: list[float] = []
    attempts = 0

    def recover_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, text="Too Many Requests")
        return httpx.Response(
            200,
            json={"count": 1, "results": [make_adzuna_raw_job(job_id="rl-1", title="Data Analyst")]},
        )

    client = AdzunaClient(
        _make_settings(adzuna_max_http_retries=2),
        transport=httpx.MockTransport(recover_handler),
        sleep_fn=lambda sec: sleep_durations.append(sec),
    )
    result = client.search_jobs(query="Data Analyst", location="Bangalore")
    assert attempts == 2
    assert result.http_retries_used == 1
    assert sleep_durations == [1.5]
    assert len(result.raw_jobs) == 1

    persistent_attempts = 0

    def always_429(request: httpx.Request) -> httpx.Response:
        nonlocal persistent_attempts
        persistent_attempts += 1
        return httpx.Response(429, headers={"Retry-After": "1"}, text="Rate limited")

    client2 = AdzunaClient(
        _make_settings(adzuna_max_http_retries=2),
        transport=httpx.MockTransport(always_429),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(JobsAPIRateLimitError):
        client2.search_jobs(query="Data Analyst", location="Bangalore")
    assert persistent_attempts == 3  # 1 initial + 2 retries


def test_j_and_m_timeout_handling_and_bounded_retry_behaviour() -> None:
    """Tests J & M: Timeout retries up to max_http_retries and stops cleanly."""
    attempts = 0

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("Simulated read timeout", request=request)

    client = AdzunaClient(
        _make_settings(adzuna_timeout_seconds=2.5, adzuna_max_http_retries=2),
        transport=httpx.MockTransport(timeout_handler),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(JobsAPIError) as exc_info:
        client.search_jobs(query="Data Analyst", location="Bangalore")

    assert attempts == 3  # 1 initial + 2 bounded retries
    assert "timed out" in exc_info.value.message.lower()


def test_k_transient_5xx_recovers_and_partial_pagination_preserves_page_1() -> None:
    """Test K: 5xx retries and recovers; if page 2 fails permanently, page 1 data is preserved."""
    attempts = 0

    def transient_503_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(
            200,
            json={"count": 1, "results": [make_adzuna_raw_job(job_id="ok-503", title="Data Analyst")]},
        )

    client = AdzunaClient(
        _make_settings(adzuna_max_http_retries=2),
        transport=httpx.MockTransport(transient_503_handler),
        sleep_fn=lambda _: None,
    )
    res = client.search_jobs(query="Data Analyst", location="Bangalore")
    assert res.http_retries_used == 1
    assert len(res.raw_jobs) == 1

    def page2_fails_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search/1"):
            return httpx.Response(
                200,
                json={
                    "count": 4,
                    "results": [
                        make_adzuna_raw_job(job_id="keep-1", title="Data Analyst 1"),
                        make_adzuna_raw_job(job_id="keep-2", title="Data Analyst 2"),
                    ],
                },
            )
        return httpx.Response(502, text="Bad Gateway")

    client2 = AdzunaClient(
        _make_settings(adzuna_results_per_page=2, adzuna_max_pages_per_query=2, adzuna_max_http_retries=1),
        transport=httpx.MockTransport(page2_fails_handler),
        sleep_fn=lambda _: None,
    )
    partial_res = client2.search_jobs(query="Data Analyst", location="Bangalore", max_results=4)
    assert partial_res.partial_failure is True
    assert partial_res.pages_fetched == 1
    assert [j["id"] for j in partial_res.raw_jobs] == ["keep-1", "keep-2"]
    assert len(partial_res.warnings) >= 1


def test_country_alias_normalization_defaults_overrides_and_invalid_values() -> None:
    """Country normalization maps aliases cleanly, uses configured defaults, and rejects invalid codes."""
    from pydantic import ValidationError

    # India & 'in' + non-India aliases
    assert normalize_adzuna_country_code("India") == "in"
    assert normalize_adzuna_country_code("IN") == "in"
    assert normalize_adzuna_country_code("United States") == "us"
    assert normalize_adzuna_country_code("U.S.A.") == "us"
    assert normalize_adzuna_country_code("UK") == "gb"
    assert normalize_adzuna_country_code("Deutschland") == "de"
    assert normalize_adzuna_country_code("zz") is None
    assert normalize_adzuna_country_code("Atlantis") is None

    # Explicit overrides (aliases & ISO codes) win over location text
    assert resolve_adzuna_country("Austin, Texas", explicit_country="India") == "in"
    assert resolve_adzuna_country("Bangalore", explicit_country="Canada") == "ca"

    # Word-boundary prevents "Indiana" from matching "India"
    assert resolve_adzuna_country("Indianapolis, Indiana", default_country="us") == "us"

    # Omitted country falls back to configured ADZUNA_COUNTRY default (not hardcoded to India)
    assert resolve_adzuna_country("Unknown City", default_country="gb") == "gb"
    client_gb = AdzunaClient(_make_settings(adzuna_country="gb"), sleep_fn=lambda _: None)
    assert client_gb._settings.adzuna_country == "gb"

    # Settings normalizes country aliases and rejects invalid ADZUNA_COUNTRY
    assert _make_settings(adzuna_country="India").adzuna_country == "in"
    assert _make_settings(adzuna_country="United Kingdom").adzuna_country == "gb"
    with pytest.raises(ValidationError):
        _make_settings(adzuna_country="zz")

    # Invalid explicit or default country raises clear errors instead of calling Adzuna silently
    with pytest.raises(JobsAPIError):
        resolve_adzuna_country("Bangalore", explicit_country="zz")
    with pytest.raises(ConfigurationError):
        resolve_adzuna_country("Unknown City", default_country="zz")
