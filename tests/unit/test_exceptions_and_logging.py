"""Unit tests for exception hierarchy and secret redaction in logs."""

from __future__ import annotations

import logging

from app.core.exceptions import JobsAPIRateLimitError, TalentScoutError
from app.core.logging import REDACTED_PLACEHOLDER, SecretRedactionFilter


def test_exception_metadata() -> None:
    err = JobsAPIRateLimitError("Rate limit exceeded", details={"retry_after": 30})
    assert isinstance(err, TalentScoutError)
    assert err.error_code == "JOBS_API_RATE_LIMIT"
    assert err.status_code == 429
    assert err.details == {"retry_after": 30}


def test_secret_redaction_filter_masks_known_and_pattern_secrets() -> None:
    redaction_filter = SecretRedactionFilter(secrets=["my-live-adzuna-key"])
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Calling API with my-live-adzuna-key and api_key=abc123xyz",
        args=(),
        exc_info=None,
    )
    assert redaction_filter.filter(record) is True
    assert "my-live-adzuna-key" not in record.msg
    assert "abc123xyz" not in record.msg
    assert REDACTED_PLACEHOLDER in record.msg
