"""Normalization of raw Adzuna API job payloads into validated JobPosting models."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Optional

from app.models.postings import JobPosting


def _parse_iso_datetime(raw_value: Any) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp into a timezone-aware UTC datetime."""
    if not raw_value or not isinstance(raw_value, str):
        return None
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(cleaned)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        return None


def _parse_float(raw_value: Any) -> Optional[float]:
    if raw_value is None or raw_value == "":
        return None
    try:
        val = float(raw_value)
        return val if val >= 0 else None
    except (TypeError, ValueError):
        return None


def _parse_predicted_flag(raw_value: Any) -> Optional[bool]:
    if raw_value is None:
        return None
    if isinstance(raw_value, bool):
        return raw_value
    if isinstance(raw_value, (int, float)):
        return bool(raw_value)
    if isinstance(raw_value, str):
        lowered = raw_value.strip().lower()
        if lowered in ("1", "true", "yes"):
            return True
        if lowered in ("0", "false", "no"):
            return False
    return None


def _extract_employment_type(raw: dict[str, Any]) -> Optional[str]:
    """Combine Adzuna contract_time and contract_type only when present."""
    parts: list[str] = []
    contract_time = raw.get("contract_time")
    contract_type = raw.get("contract_type")
    if isinstance(contract_time, str) and contract_time.strip():
        parts.append(contract_time.strip().replace("_", "-"))
    if isinstance(contract_type, str) and contract_type.strip():
        parts.append(contract_type.strip().replace("_", "-"))
    return ", ".join(parts) if parts else None


def normalize_adzuna_job(
    raw: dict[str, Any],
    *,
    fetched_at: Optional[datetime] = None,
) -> tuple[Optional[JobPosting], list[str]]:
    """Convert one raw Adzuna job dict into a validated ``JobPosting``.

    Never fabricates missing fields. Adzuna does not explicitly include currency
    or salary period per record, so ``salary_currency`` and ``salary_period``
    remain ``None`` while ``salary_is_predicted`` is preserved honestly.
    """
    warnings: list[str] = []
    if not isinstance(raw, dict):
        return None, ["Skipped malformed non-dict Adzuna job item."]

    title = raw.get("title")
    if not isinstance(title, str) or not title.strip():
        return None, ["Skipped Adzuna job record missing a valid title."]

    source_job_id = str(raw["id"]).strip() if raw.get("id") is not None else None
    company_obj = raw.get("company")
    company = (
        company_obj.get("display_name")
        if isinstance(company_obj, dict)
        else (company_obj if isinstance(company_obj, str) else None)
    )
    location_obj = raw.get("location")
    location = (
        location_obj.get("display_name")
        if isinstance(location_obj, dict)
        else (location_obj if isinstance(location_obj, str) else None)
    )

    salary_min = _parse_float(raw.get("salary_min"))
    salary_max = _parse_float(raw.get("salary_max"))
    if salary_min is not None and salary_max is not None and salary_max < salary_min:
        warnings.append(
            f"Discarded inconsistent salary bounds on Adzuna job '{source_job_id or title}'."
        )
        salary_min = None
        salary_max = None

    salary_is_predicted = _parse_predicted_flag(raw.get("salary_is_predicted"))
    if (salary_min is not None or salary_max is not None) and salary_is_predicted:
        warnings.append(
            "Some Adzuna postings contain predicted salaries (salary_is_predicted=1) rather than employer-disclosed pay."
        )

    if salary_min is not None or salary_max is not None:
        warnings.append(
            "Adzuna job records do not declare salary currency or period explicitly; values are preserved raw for Batch 4 normalization."
        )

    stable_seed = f"adzuna|{source_job_id or ''}|{raw.get('redirect_url') or ''}|{title.strip()}"
    posting_id = (
        f"adzuna_{source_job_id}"
        if source_job_id
        else f"adzuna_{hashlib.sha256(stable_seed.encode('utf-8')).hexdigest()[:12]}"
    )

    posting = JobPosting(
        posting_id=posting_id,
        source="adzuna",
        source_job_id=source_job_id,
        title=title.strip(),
        company=company,
        location=location,
        description=raw.get("description") if isinstance(raw.get("description"), str) else None,
        posted_at=_parse_iso_datetime(raw.get("created")),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency=None,
        salary_period=None,
        salary_is_predicted=salary_is_predicted,
        employment_type=_extract_employment_type(raw),
        work_mode=None,
        original_url=raw.get("redirect_url") if isinstance(raw.get("redirect_url"), str) else None,
        fetched_at=fetched_at or datetime.now(timezone.utc),
    )
    return posting, warnings
