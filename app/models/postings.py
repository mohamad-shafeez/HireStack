"""Normalized job posting schema that preserves missing API fields honestly."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SalaryPeriod(str, Enum):
    """Supported salary reporting periods."""

    ANNUAL = "annual"
    MONTHLY = "monthly"
    WEEKLY = "weekly"
    DAILY = "daily"
    HOURLY = "hourly"
    UNKNOWN = "unknown"


class JobPosting(BaseModel):
    """Standardized job advertisement record across job API adapters.

    Missing API values remain ``None`` and are never fabricated.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    posting_id: str = Field(..., min_length=1, description="Internal unique posting identifier.")
    source: str = Field(..., min_length=1, description="Source provider name (e.g., 'adzuna').")
    source_job_id: Optional[str] = Field(
        default=None,
        description="Upstream provider's unique job identifier.",
    )
    title: str = Field(..., min_length=1, description="Job posting title.")
    company: Optional[str] = Field(default=None, description="Hiring employer name, if disclosed.")
    location: Optional[str] = Field(default=None, description="Job location string, if disclosed.")
    description: Optional[str] = Field(
        default=None,
        description="Job description text or snippet returned by the API.",
    )
    posted_at: Optional[datetime] = Field(
        default=None,
        description="Timezone-aware UTC publication timestamp if provided by the jobs API.",
    )
    salary_min: Optional[float] = Field(
        default=None,
        ge=0,
        description="Minimum disclosed salary in original currency and period.",
    )
    salary_max: Optional[float] = Field(
        default=None,
        ge=0,
        description="Maximum disclosed salary in original currency and period.",
    )
    salary_currency: Optional[str] = Field(
        default=None,
        min_length=3,
        max_length=3,
        description="3-letter ISO currency code if explicitly known.",
    )
    salary_period: Optional[SalaryPeriod] = Field(
        default=None,
        description="Original salary period if explicitly known (never guessed).",
    )
    salary_is_predicted: Optional[bool] = Field(
        default=None,
        description="True when the upstream provider estimated the salary rather than the employer disclosing it.",
    )
    employment_type: Optional[str] = Field(
        default=None,
        description="Employment type (e.g., full-time, contract), if disclosed.",
    )
    work_mode: Optional[str] = Field(
        default=None,
        description="Work arrangement (e.g., remote, hybrid, on-site), if disclosed.",
    )
    original_url: Optional[str] = Field(
        default=None,
        description="Direct URL to the original job advertisement.",
    )
    fetched_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when the record was retrieved.",
    )

    @field_validator(
        "source_job_id",
        "company",
        "location",
        "description",
        "salary_currency",
        "employment_type",
        "work_mode",
        "original_url",
        mode="before",
    )
    @classmethod
    def blank_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("salary_currency")
    @classmethod
    def uppercase_currency(cls, value: Optional[str]) -> Optional[str]:
        return value.upper() if value else None

    @model_validator(mode="after")
    def validate_salary_bounds(self) -> "JobPosting":
        if (
            self.salary_min is not None
            and self.salary_max is not None
            and self.salary_max < self.salary_min
        ):
            raise ValueError("salary_max must be greater than or equal to salary_min.")
        return self
