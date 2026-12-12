"""Pytest fixtures for HireStack (Talent Market Scout Agent)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from tests.fixtures.fake_jobs_client import FakeJobsAPIClient
from tests.fixtures.stub_llm import StubScoutLLMClient


@pytest.fixture()
def tmp_db_path(tmp_path: Path) -> Path:
    """Return an isolated temporary SQLite path inside pytest's tmp_path."""
    return tmp_path / "nested_data" / "test_talent_scout.db"


@pytest.fixture()
def test_settings(tmp_db_path: Path) -> Settings:
    """Return isolated Settings using a temporary database and no external API keys."""
    return Settings(
        _env_file=None,
        app_env="test",
        log_level="DEBUG",
        database_path=str(tmp_db_path),
        min_relevant_postings=15,
    )


@pytest.fixture()
def stub_llm() -> StubScoutLLMClient:
    """Return a fresh deterministic stub LLM client."""
    return StubScoutLLMClient()


@pytest.fixture()
def fake_jobs_client() -> FakeJobsAPIClient:
    """Return a deterministic offline JobsAPIClient fixture."""
    return FakeJobsAPIClient(default_count_per_query=8)


@pytest.fixture()
def client(
    test_settings: Settings,
    stub_llm: StubScoutLLMClient,
    fake_jobs_client: FakeJobsAPIClient,
) -> TestClient:
    """Return a FastAPI TestClient wired to isolated test settings, stub LLM, and fake jobs client."""
    app = create_app(
        settings=test_settings,
        llm_client=stub_llm,
        jobs_client=fake_jobs_client,
    )
    return TestClient(app, raise_server_exceptions=False)
