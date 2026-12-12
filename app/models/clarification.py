"""Pydantic models for LLM clarity assessment and user clarification answers."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ClarityAssessment(BaseModel):
    """Structured LLM evaluation of whether a hiring request is clear enough to plan."""

    model_config = ConfigDict(str_strip_whitespace=True)

    is_clear: bool = Field(
        ...,
        description="True when role and location are specific enough to plan a job search.",
    )
    reason: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Short explanation of why the request is clear or ambiguous.",
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions when is_clear is False.",
    )
    missing_information: list[str] = Field(
        default_factory=list,
        description="Specific ambiguities or missing constraints identified.",
    )

    @field_validator("questions", "missing_information", mode="after")
    @classmethod
    def clean_list(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        cleaned: list[str] = []
        for item in values:
            text = item.strip()
            if text and text.lower() not in seen:
                seen.add(text.lower())
                cleaned.append(text)
        return cleaned

    @model_validator(mode="after")
    def validate_clarity_consistency(self) -> "ClarityAssessment":
        if self.is_clear:
            # Clear requests must not carry leftover questions.
            self.questions = []
        else:
            if not self.questions:
                raise ValueError(
                    "An unclear ClarityAssessment must include 1 to 3 clarifying questions."
                )
            if len(self.questions) > 3:
                raise ValueError("ClarityAssessment may ask at most 3 questions per round.")
        return self


class ClarificationAnswerPayload(BaseModel):
    """Validated user answers submitted to resume a clarification interrupt."""

    model_config = ConfigDict(str_strip_whitespace=True)

    answers: list[str] = Field(
        ...,
        min_length=1,
        max_length=3,
        description="Non-empty answers corresponding to the agent's clarification questions.",
    )

    @field_validator("answers", mode="after")
    @classmethod
    def ensure_non_empty_answers(cls, values: list[str]) -> list[str]:
        cleaned = [item.strip() for item in values]
        if any(not item for item in cleaned):
            raise ValueError("Each clarification answer must be non-empty.")
        return cleaned
