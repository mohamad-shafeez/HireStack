"""Unit tests for centralized Pydantic Settings configuration."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_default_configuration_loads_without_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Config must load cleanly with zero external API keys set."""
    for env_var in (
        "APP_NAME",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "ADZUNA_APP_ID",
        "ADZUNA_APP_KEY",
        "LLM_PROVIDER",
        "LLM_MODEL",
    ):
        monkeypatch.delenv(env_var, raising=False)

    settings = Settings(_env_file=None)
    assert settings.app_name == "HireStack"
    assert settings.app_tagline == "Talent market intelligence before the job ad."
    assert settings.app_env == "development"
    assert settings.target_postings == 100
    assert settings.search_date_range_days == 30
    assert settings.analysis_batch_size == 50
    assert settings.max_search_expansions == 2
    assert settings.max_clarification_rounds == 2
    assert settings.adzuna_app_id is None
    assert settings.llm_provider is None


def test_configuration_validates_bounds() -> None:
    """Invalid agent bounds (e.g., >2 search expansions) must raise ValidationError."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_search_expansions=3)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, analysis_batch_size=0)


def test_secret_values_are_masked_in_safe_summary() -> None:
    """Safe summary must never leak configured API credentials."""
    settings = Settings(
        _env_file=None,
        adzuna_app_id="secret-app-id-123",
        adzuna_app_key="secret-app-key-456",
        gemini_api_key="super-secret-gemini-key",
    )
    summary = settings.get_safe_summary()
    serialized = str(summary)
    assert "secret-app-id-123" not in serialized
    assert "secret-app-key-456" not in serialized
    assert "super-secret-gemini-key" not in serialized
    assert summary["adzuna_configured"] is True
    assert summary["gemini_key_configured"] is True
