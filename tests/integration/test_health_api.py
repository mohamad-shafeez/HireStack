"""Integration tests for FastAPI health endpoint and safe exception handling."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.exceptions import AppValidationError
from app.main import create_app
from tests.fixtures.stub_llm import StubScoutLLMClient


def test_health_endpoint_returns_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app_name"] == "HireStack"
    assert payload["environment"] == "test"
    assert payload["database_status"] == "ok"
    assert payload["graph_compiled"] is True
    assert "timestamp" in payload


def test_exception_handlers_return_safe_json_without_stack_traces(
    test_settings: Settings,
) -> None:
    app = create_app(settings=test_settings, llm_client=StubScoutLLMClient())

    @app.get("/_test_app_error")
    def trigger_app_error() -> None:
        raise AppValidationError("Sample validation issue", details={"field": "role"})

    @app.get("/_test_unexpected_error")
    def trigger_unexpected_error() -> None:
        raise RuntimeError("Sensitive internal database string")

    test_client = TestClient(app, raise_server_exceptions=False)

    res_app = test_client.get("/_test_app_error")
    assert res_app.status_code == 422
    assert res_app.json()["error_code"] == "VALIDATION_ERROR"
    assert res_app.json()["message"] == "Sample validation issue"

    res_unexpected = test_client.get("/_test_unexpected_error")
    assert res_unexpected.status_code == 500
    body = res_unexpected.json()
    assert body["error_code"] == "INTERNAL_SERVER_ERROR"
    assert "Sensitive internal database string" not in str(body)
    assert "Traceback" not in str(body)
