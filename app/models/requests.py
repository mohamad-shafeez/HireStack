"""Request and API response schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HiringRequest(BaseModel):
    """Normalized hiring request submitted by a user or CSM.

    Includes ``existing_jd`` reserved for Feature B (Client-Ready JD Lead &
    Market-Gap Audit in Batch 5).
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    role: str = Field(
        ...,
        min_length=2,
        max_length=150,
        description="Target job title or role (e.g., 'Data Analyst').",
    )
    location: str = Field(
        ...,
        min_length=2,
        max_length=150,
        description="Target city, region, or country (e.g., 'Bangalore').",
    )
    seniority: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Optional experience level or seniority band (e.g., '2-4 years', 'Senior').",
    )
    work_mode: Optional[str] = Field(
        default=None,
        max_length=50,
        description="Optional work arrangement (e.g., 'remote', 'hybrid', 'on-site').",
    )
    currency: Optional[str] = Field(
        default=None,
        min_length=3,
        max_length=3,
        description="Optional 3-letter ISO-4217 currency code (e.g., 'INR', 'USD').",
    )
    employment_type: Optional[str] = Field(
        default=None,
        max_length=50,
        description="Optional employment type (e.g., 'full-time', 'contract').",
    )
    additional_requirements: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Optional extra context or constraints from the hiring team.",
    )
    existing_jd: Optional[str] = Field(
        default=None,
        max_length=15000,
        description=(
            "Optional existing draft job description reserved for Batch 5 "
            "market-gap auditing."
        ),
    )

    @field_validator(
        "seniority",
        "work_mode",
        "currency",
        "employment_type",
        "additional_requirements",
        "existing_jd",
        mode="before",
    )
    @classmethod
    def empty_string_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("currency")
    @classmethod
    def uppercase_currency(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not value.isalpha():
            raise ValueError("Currency must be a 3-letter alphabetic ISO code (e.g., INR, USD).")
        return value.upper()


class HealthResponse(BaseModel):
    """Response model for GET /health."""

    status: str = Field(..., description="Overall service health ('ok' or 'degraded').")
    app_name: str
    environment: str
    database_status: str
    graph_compiled: bool
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ErrorResponse(BaseModel):
    """Standardized public error response (never leaks stack traces or secrets)."""

    error_code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
