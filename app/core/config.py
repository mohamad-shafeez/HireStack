"""Centralized application configuration loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal, Optional

from pydantic import AliasChoices, Field, SecretStr, field_validator

from app.core.countries import normalize_adzuna_country_code
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings backed by environment variables and .env files.

    All external API credentials remain optional at application startup and are
    stored as ``SecretStr`` so they are masked automatically in reprs and never
    written to logs.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    app_name: str = Field(
        default="HireStack",
        description="Human-readable product display name.",
    )
    app_tagline: str = Field(
        default="Talent market intelligence before the job ad.",
        description="Product tagline shown in the UI and metadata.",
    )
    app_env: Literal["development", "staging", "production", "test"] = Field(
        default="development",
        description="Runtime environment name.",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Standard Python logging level.",
    )
    cors_origins: str = Field(
        default="http://localhost:3000,http://localhost:8000,http://127.0.0.1:8000",
        description="Comma-separated list of allowed CORS origins.",
    )

    # --- Database ---
    database_path: str = Field(
        default="data/talent_market_scout.db",
        description="Relative or configurable path to the SQLite database file.",
    )

    # --- Dual LLM Configuration (Gemini Primary + Groq Fallback; credentials optional at startup) ---
    llm_provider: Optional[str] = Field(
        default=None,
        description="Configured primary LLM provider identifier (google/gemini or groq).",
    )
    llm_fallback_provider: Optional[str] = Field(
        default=None,
        description="Optional fallback LLM provider identifier (groq or google/gemini).",
    )
    llm_model: Optional[str] = Field(
        default=None,
        description="Configured primary runtime LLM model identifier (never hardcoded).",
    )
    llm_fallback_model: Optional[str] = Field(
        default=None,
        description="Optional fallback LLM model identifier used if primary fails after bounded retries.",
    )
    llm_timeout_seconds: float = Field(
        default=45.0,
        ge=5.0,
        le=180.0,
        description="Per-request timeout in seconds for LLM provider calls.",
    )
    llm_primary_max_retries: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Bounded primary retry limit on transient/rate-limit errors before cross-provider fallback.",
    )
    brief_generation_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum corrective retries for structured MarketBrief generation before fallback.",
    )
    gemini_api_key: Optional[SecretStr] = Field(default=None)
    groq_api_key: Optional[SecretStr] = Field(default=None)
    openai_api_key: Optional[SecretStr] = Field(default=None)
    anthropic_api_key: Optional[SecretStr] = Field(default=None)

    # --- Jobs API (Adzuna) ---
    adzuna_app_id: Optional[SecretStr] = Field(default=None)
    adzuna_app_key: Optional[SecretStr] = Field(default=None)
    adzuna_country: str = Field(
        default="in",
        min_length=2,
        max_length=2,
        validation_alias=AliasChoices(
            "ADZUNA_COUNTRY",
            "ADZUNA_DEFAULT_COUNTRY",
            "adzuna_country",
            "adzuna_default_country",
        ),
        description="Default ISO-3166 alpha-2 country code for Adzuna searches (e.g., in, us, gb).",
    )
    adzuna_results_per_page: int = Field(
        default=50,
        ge=1,
        le=50,
        description="Number of results per Adzuna page (Adzuna maximum is 50).",
    )
    adzuna_max_pages_per_query: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum pages fetched per individual query.",
    )
    adzuna_timeout_seconds: float = Field(
        default=15.0,
        ge=1.0,
        le=60.0,
        description="HTTP timeout per Adzuna request in seconds.",
    )
    adzuna_max_http_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Bounded HTTP retry limit for transient network/429/5xx errors (separate from search expansions).",
    )

    # --- Agent & Search Configuration ---
    target_postings: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Target number of unique relevant postings per research run.",
    )
    min_relevant_postings: int = Field(
        default=25,
        ge=1,
        le=500,
        description="Minimum unique relevant postings before search coverage is considered sufficient.",
    )
    search_date_range_days: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Default lookback window (days) for job postings.",
    )
    max_search_expansions: int = Field(
        default=2,
        ge=0,
        le=2,
        description="Maximum search broadening retries (Joveo assessment cap: 2).",
    )
    max_clarification_rounds: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Maximum human-in-the-loop clarification rounds.",
    )
    max_search_tool_rounds: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Maximum LLM->tool->LLM rounds per search pass.",
    )
    max_search_tool_calls: int = Field(
        default=8,
        ge=1,
        le=20,
        description="Maximum total search tool invocations per search pass.",
    )

    # --- Batch 4: Parallel Market Analysis, Salary & Confidence Settings ---
    analysis_batch_size: int = Field(
        default=50,
        ge=1,
        le=200,
        description="Postings processed per parallel LangGraph Send batch (Batch 4).",
    )
    analysis_max_concurrency: int = Field(
        default=4,
        ge=1,
        le=16,
        description="Maximum concurrent LangGraph Send workers to avoid exhausting LLM rate limits.",
    )
    analysis_batch_max_retries: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Bounded retry count for a single failed skill-extraction batch.",
    )
    hours_per_work_week: float = Field(
        default=40.0,
        ge=1.0,
        le=80.0,
        description="Documented work-hours-per-week assumption for hourly-to-annual salary conversion.",
    )
    work_weeks_per_year: float = Field(
        default=52.0,
        ge=1.0,
        le=53.0,
        description="Documented work-weeks-per-year assumption for hourly-to-annual salary conversion.",
    )
    confidence_high_min_postings: int = Field(
        default=30,
        ge=1,
        le=500,
        description="Minimum supporting postings required for High confidence (with adequate coverage).",
    )
    confidence_medium_min_postings: int = Field(
        default=10,
        ge=1,
        le=200,
        description="Minimum supporting postings required for Medium confidence.",
    )
    confidence_min_coverage_pct: float = Field(
        default=80.0,
        ge=0.0,
        le=100.0,
        description="Minimum successful batch extraction coverage (%) required to award High confidence.",
    )

    @property
    def adzuna_default_country(self) -> str:
        """Backward-compatible alias for adzuna_country."""
        return self.adzuna_country

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator(
        "llm_provider",
        "llm_fallback_provider",
        "llm_model",
        "llm_fallback_model",
        mode="before",
    )
    @classmethod
    def blank_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value.strip() if isinstance(value, str) else value

    @field_validator("adzuna_country", mode="before")
    @classmethod
    def normalize_country(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = normalize_adzuna_country_code(value)
            if normalized is None:
                raise ValueError(
                    f"Unsupported ADZUNA_COUNTRY '{value}'. Expected a valid 2-letter Adzuna country code or country name."
                )
            return normalized
        return value

    @field_validator("database_path")
    @classmethod
    def validate_database_path(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("database_path cannot be empty.")
        return cleaned

    @property
    def cors_origin_list(self) -> list[str]:
        """Return parsed list of non-empty CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def database_url(self) -> str:
        """Return SQLite URL representation for diagnostics."""
        return f"sqlite:///{self.database_path}"

    def configured_secret_values(self) -> list[str]:
        """Return raw non-empty secret strings solely for log redaction filters."""
        candidates = [
            self.gemini_api_key,
            self.groq_api_key,
            self.openai_api_key,
            self.anthropic_api_key,
            self.adzuna_app_id,
            self.adzuna_app_key,
        ]
        values: list[str] = []
        for secret in candidates:
            if secret is not None:
                raw = secret.get_secret_value().strip()
                if raw:
                    values.append(raw)
        return values

    def get_safe_summary(self) -> dict[str, Any]:
        """Return non-sensitive configuration metadata safe for logs or diagnostics."""
        return {
            "app_name": self.app_name,
            "app_env": self.app_env,
            "log_level": self.log_level,
            "database_path": self.database_path,
            "llm_provider": self.llm_provider or "unconfigured",
            "llm_fallback_provider": self.llm_fallback_provider or "unconfigured",
            "llm_model": self.llm_model or "unconfigured",
            "llm_fallback_model": self.llm_fallback_model or "unconfigured",
            "llm_timeout_seconds": self.llm_timeout_seconds,
            "llm_primary_max_retries": self.llm_primary_max_retries,
            "brief_generation_max_retries": self.brief_generation_max_retries,
            "gemini_key_configured": bool(self.gemini_api_key),
            "groq_key_configured": bool(self.groq_api_key),
            "adzuna_configured": bool(self.adzuna_app_id and self.adzuna_app_key),
            "adzuna_country": self.adzuna_country,
            "adzuna_results_per_page": self.adzuna_results_per_page,
            "adzuna_max_pages_per_query": self.adzuna_max_pages_per_query,
            "target_postings": self.target_postings,
            "min_relevant_postings": self.min_relevant_postings,
            "search_date_range_days": self.search_date_range_days,
            "analysis_batch_size": self.analysis_batch_size,
            "analysis_max_concurrency": self.analysis_max_concurrency,
            "hours_per_work_week": self.hours_per_work_week,
            "work_weeks_per_year": self.work_weeks_per_year,
            "max_search_expansions": self.max_search_expansions,
            "max_clarification_rounds": self.max_clarification_rounds,
            "max_search_tool_rounds": self.max_search_tool_rounds,
            "max_search_tool_calls": self.max_search_tool_calls,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
