"""Search planning, approval decision, expansion, and search-attempt audit models."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SearchPlanStatus(str, Enum):
    """Lifecycle status of a generated search plan."""

    PENDING = "pending"
    APPROVED = "approved"
    EDITED = "edited"
    REJECTED = "rejected"


class SearchPlan(BaseModel):
    """Structured search plan reviewed by a human before calling the jobs API."""

    model_config = ConfigDict(str_strip_whitespace=True)

    primary_title: str = Field(..., min_length=2, max_length=150)
    alternative_titles: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Additional title variants to query (at most 5, deduplicated).",
    )
    location: str = Field(..., min_length=2, max_length=150)
    seniority: Optional[str] = Field(default=None, max_length=100)
    work_mode: Optional[str] = Field(default=None, max_length=50)
    date_range_days: int = Field(default=30, ge=1, le=365)
    target_postings: int = Field(default=100, ge=1, le=1000)
    search_keywords: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="Optional supplementary query keywords.",
    )
    search_rationale: Optional[str] = Field(
        default=None,
        max_length=1000,
        description="Brief explanation of why these titles and parameters were chosen.",
    )

    @field_validator("seniority", "work_mode", "search_rationale", mode="before")
    @classmethod
    def blank_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("alternative_titles", "search_keywords", mode="after")
    @classmethod
    def deduplicate_clean_list(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        cleaned: list[str] = []
        for item in values:
            text = item.strip()
            if text and text.lower() not in seen:
                seen.add(text.lower())
                cleaned.append(text)
        return cleaned

    @model_validator(mode="after")
    def remove_primary_title_from_alternatives(self) -> "SearchPlan":
        primary_lower = self.primary_title.lower()
        self.alternative_titles = [
            title for title in self.alternative_titles if title.lower() != primary_lower
        ]
        return self


class SearchPlanDecisionPayload(BaseModel):
    """Validated human decision submitted to resume the search-plan approval interrupt."""

    model_config = ConfigDict(str_strip_whitespace=True)

    action: Literal["approve", "reject"] = Field(
        ...,
        description="Whether to approve (as-is or edited) or reject the search plan.",
    )
    edited_plan: Optional[SearchPlan] = Field(
        default=None,
        description="Optional edited SearchPlan when action is 'approve'.",
    )
    reason: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Optional reason provided when rejecting the search plan.",
    )

    @model_validator(mode="after")
    def validate_decision_fields(self) -> "SearchPlanDecisionPayload":
        if self.action == "reject" and self.edited_plan is not None:
            raise ValueError("edited_plan cannot be provided when action is 'reject'.")
        return self


class SearchExpansionPlan(BaseModel):
    """Structured broadening strategy generated when initial results are insufficient."""

    model_config = ConfigDict(str_strip_whitespace=True)

    additional_queries: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 new, role-relevant title or keyword queries not previously executed.",
    )
    rationale: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Explanation of why these broadened queries remain relevant to the approved role.",
    )

    @field_validator("additional_queries", mode="after")
    @classmethod
    def deduplicate_queries(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        cleaned: list[str] = []
        for item in values:
            text = item.strip()
            if text and text.lower() not in seen:
                seen.add(text.lower())
                cleaned.append(text)
        return cleaned


class SearchAttempt(BaseModel):
    """Audit record for a single jobs API search query execution."""

    attempt_number: int = Field(..., ge=1)
    is_expansion: bool = Field(
        default=False,
        description="True when executed during a search-expansion pass.",
    )
    expansion_round: int = Field(
        default=0,
        ge=0,
        le=2,
        description="0 for initial search, 1 for first expansion, 2 for second expansion.",
    )
    query: str = Field(..., min_length=1)
    location: str = Field(..., min_length=1)
    country: Optional[str] = Field(default=None)
    date_range_days: int = Field(..., ge=1, le=365)
    pages_fetched: int = Field(default=0, ge=0)
    http_retries_used: int = Field(default=0, ge=0)
    raw_results_count: int = Field(default=0, ge=0)
    unique_added_count: int = Field(default=0, ge=0)
    status: str = Field(default="pending", description="e.g., succeeded, partial, empty, failed.")
    error_message: Optional[str] = Field(default=None)
    executed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
