"""Deterministic relevance filtering for collected job postings."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Optional

from pydantic import BaseModel, Field

from app.models.postings import JobPosting
from app.models.search import SearchPlan

_STOPWORDS = {
    "and",
    "or",
    "the",
    "for",
    "of",
    "in",
    "to",
    "a",
    "an",
    "at",
    "with",
    "senior",
    "junior",
    "lead",
    "staff",
    "principal",
    "associate",
    "entry",
    "level",
    "mid",
    "ii",
    "iii",
    "iv",
}


def _extract_meaningful_tokens(text: str) -> set[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return {tok for tok in cleaned.split() if len(tok) >= 2 and tok not in _STOPWORDS}


class RelevanceFilterResult(BaseModel):
    """Structured output of deterministic relevance filtering."""

    fetched_count: int = Field(default=0, ge=0)
    retained_postings: list[JobPosting] = Field(default_factory=list)
    irrelevant_count: int = Field(default=0, ge=0)
    rejection_reasons: dict[str, int] = Field(default_factory=dict)


def filter_relevant_postings(
    postings: list[JobPosting],
    search_plan: SearchPlan,
    *,
    reference_time: Optional[datetime] = None,
) -> RelevanceFilterResult:
    """Retain postings relevant to the approved SearchPlan using transparent rules.

    Rules:
    1. Role relevance: The posting title must share at least one meaningful role
       token with ``primary_title``, ``alternative_titles``, or ``search_keywords``
       (or match a full planned title phrase in title/description).
    2. Date range: If ``posted_at`` is present, reject postings older than
       ``date_range_days + 1`` days. Never reject solely because ``posted_at`` is None.
    3. Work mode: If BOTH ``search_plan.work_mode`` and ``posting.work_mode`` are
       explicitly present and disagree, reject. Never reject when ``posting.work_mode`` is None.
    """
    now = reference_time or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=search_plan.date_range_days + 1)

    planned_titles = [search_plan.primary_title, *search_plan.alternative_titles]
    title_phrases = [t.strip().lower() for t in planned_titles if t.strip()]

    role_tokens: set[str] = set()
    for title in planned_titles:
        role_tokens.update(_extract_meaningful_tokens(title))
    keyword_tokens: set[str] = set()
    for kw in search_plan.search_keywords:
        keyword_tokens.update(_extract_meaningful_tokens(kw))

    expected_work_mode = (
        search_plan.work_mode.strip().lower() if search_plan.work_mode else None
    )

    retained: list[JobPosting] = []
    reasons: dict[str, int] = {}
    irrelevant = 0

    for posting in postings:
        rejection_reason: Optional[str] = None

        # 1. Role relevance check
        posting_title_lower = posting.title.lower()
        posting_title_tokens = _extract_meaningful_tokens(posting.title)
        posting_desc_lower = (posting.description or "").lower()

        phrase_match = any(phrase in posting_title_lower for phrase in title_phrases)
        title_token_overlap = bool(posting_title_tokens & role_tokens)
        desc_phrase_and_keyword = any(
            phrase in posting_desc_lower for phrase in title_phrases
        ) and bool(posting_title_tokens & (role_tokens | keyword_tokens))

        if not (phrase_match or title_token_overlap or desc_phrase_and_keyword):
            rejection_reason = "unrelated_role"

        # 2. Date range check (only when posted_at is present)
        if rejection_reason is None and posting.posted_at is not None:
            posted_utc = (
                posting.posted_at.astimezone(timezone.utc)
                if posting.posted_at.tzinfo is not None
                else posting.posted_at.replace(tzinfo=timezone.utc)
            )
            if posted_utc < cutoff:
                rejection_reason = "outside_date_range"

        # 3. Explicit work-mode conflict check (only when both are explicitly stated)
        if (
            rejection_reason is None
            and expected_work_mode
            and posting.work_mode
            and posting.work_mode.strip().lower() != expected_work_mode
        ):
            rejection_reason = "work_mode_mismatch"

        if rejection_reason:
            irrelevant += 1
            reasons[rejection_reason] = reasons.get(rejection_reason, 0) + 1
            continue

        retained.append(posting)

    return RelevanceFilterResult(
        fetched_count=len(postings),
        retained_postings=retained,
        irrelevant_count=irrelevant,
        rejection_reasons=reasons,
    )
