"""Normalization of raw Adzuna API job payloads into validated JobPosting models."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any, Optional

from app.models.postings import JobPosting, SalaryPeriod

# Verified mapping from Adzuna country endpoints (app/services/job_search/adzuna_client.py
# SUPPORTED_ADZUNA_COUNTRIES) to their official local ISO-4217 currency codes.
ADZUNA_COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}

_EXPLICIT_PERIOD_MAP: dict[str, SalaryPeriod] = {
    "annual": SalaryPeriod.ANNUAL,
    "annually": SalaryPeriod.ANNUAL,
    "year": SalaryPeriod.ANNUAL,
    "yearly": SalaryPeriod.ANNUAL,
    "per_year": SalaryPeriod.ANNUAL,
    "pa": SalaryPeriod.ANNUAL,
    "monthly": SalaryPeriod.MONTHLY,
    "month": SalaryPeriod.MONTHLY,
    "per_month": SalaryPeriod.MONTHLY,
    "weekly": SalaryPeriod.WEEKLY,
    "week": SalaryPeriod.WEEKLY,
    "per_week": SalaryPeriod.WEEKLY,
    "hourly": SalaryPeriod.HOURLY,
    "hour": SalaryPeriod.HOURLY,
    "per_hour": SalaryPeriod.HOURLY,
}

_PERIOD_TEXT_PATTERNS: dict[SalaryPeriod, tuple[re.Pattern[str], ...]] = {
    SalaryPeriod.ANNUAL: (
        re.compile(r"\bper\s+annum\b", re.IGNORECASE),
        re.compile(r"\bp\.?\s*a\.?\b", re.IGNORECASE),
        re.compile(r"\blpa\b", re.IGNORECASE),
        re.compile(r"/\s*(?:yr|year|annum)\b", re.IGNORECASE),
        re.compile(r"\bper\s+year\b", re.IGNORECASE),
        re.compile(r"\byearly\b", re.IGNORECASE),
        re.compile(r"\bannually\b", re.IGNORECASE),
        re.compile(r"\bannual\s+(?:salary|compensation|pay|package|ctc)\b", re.IGNORECASE),
    ),
    SalaryPeriod.MONTHLY: (
        re.compile(r"\bper\s+month\b", re.IGNORECASE),
        re.compile(r"/\s*(?:mo|month)\b", re.IGNORECASE),
        re.compile(r"\bmonthly\s+(?:salary|pay|compensation|package|stipend)\b", re.IGNORECASE),
    ),
    SalaryPeriod.WEEKLY: (
        re.compile(r"\bper\s+week\b", re.IGNORECASE),
        re.compile(r"/\s*(?:wk|week)\b", re.IGNORECASE),
        re.compile(r"\bweekly\s+(?:salary|pay|compensation|wage|rate)\b", re.IGNORECASE),
    ),
    SalaryPeriod.HOURLY: (
        re.compile(r"\bper\s+hour\b", re.IGNORECASE),
        re.compile(r"/\s*(?:hr|hour)\b", re.IGNORECASE),
        re.compile(r"\bhourly\b", re.IGNORECASE),
    ),
}

_NEGATED_WORK_MODE_RE = re.compile(
    r"\b(?:not|no|never|without|neither|non[- ]?)\s+"
    r"(?:a\s+|fully\s+|100%\s+)?(?:remote|work(?:ing)?\s+from\s+home|wfh|telecommut\w*|hybrid|"
    r"on[- ]?site|onsite|in[- ]?office|in[- ]?person)\b",
    re.IGNORECASE,
)
_HYBRID_PATTERNS = (
    re.compile(r"\bhybrid(?:\s+remote)?\b", re.IGNORECASE),
    re.compile(r"\bpartial\s+remote\b", re.IGNORECASE),
    re.compile(r"\b\d+\s*days?\s*(?:per\s+week|a\s+week|/week)?\s*in[- ]?office\b", re.IGNORECASE),
)
_REMOTE_PATTERNS = (
    re.compile(r"\b(?:fully\s+|100%\s+)?remote\b", re.IGNORECASE),
    re.compile(r"\bwork(?:ing)?\s+from\s+home\b", re.IGNORECASE),
    re.compile(r"\bwfh\b", re.IGNORECASE),
    re.compile(r"\btelecommut\w*\b", re.IGNORECASE),
)
_ONSITE_PATTERNS = (
    re.compile(r"\bon[- ]?site\b", re.IGNORECASE),
    re.compile(r"\bonsite\b", re.IGNORECASE),
    re.compile(r"\bin[- ]?office\b", re.IGNORECASE),
    re.compile(r"\bin[- ]?person\b", re.IGNORECASE),
    re.compile(r"\bwork(?:ing)?\s+from\s+(?:the\s+)?office\b", re.IGNORECASE),
    re.compile(r"\boffice[- ]?based\b", re.IGNORECASE),
)

_CURRENCY_TEXT_INDICATORS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("INR", re.compile(r"₹|\binr\b|\blpa\b", re.IGNORECASE)),
    ("GBP", re.compile(r"£|\bgbp\b", re.IGNORECASE)),
    ("EUR", re.compile(r"€|\beur\b", re.IGNORECASE)),
    ("USD", re.compile(r"\busd\b|\bus\$\s*\d", re.IGNORECASE)),
    ("AUD", re.compile(r"\baud\b|\ba\$\s*\d", re.IGNORECASE)),
    ("CAD", re.compile(r"\bcad\b|\bca\$\s*\d", re.IGNORECASE)),
    ("SGD", re.compile(r"\bsgd\b|\bs\$\s*\d", re.IGNORECASE)),
    ("NZD", re.compile(r"\bnzd\b|\bnz\$\s*\d", re.IGNORECASE)),
    ("CHF", re.compile(r"\bchf\b", re.IGNORECASE)),
    ("PLN", re.compile(r"\bpln\b", re.IGNORECASE)),
    ("BRL", re.compile(r"\bbrl\b|\br\$\s*\d", re.IGNORECASE)),
    ("MXN", re.compile(r"\bmxn\b", re.IGNORECASE)),
    ("ZAR", re.compile(r"\bzar\b", re.IGNORECASE)),
)
_BARE_DOLLAR_RE = re.compile(r"(?<![A-Za-z])\$\s*\d")
_DOLLAR_COUNTRY_CURRENCIES = frozenset({"USD", "AUD", "CAD", "SGD", "NZD", "MXN"})


def detect_work_mode(
    raw_work_mode: Optional[str] = None,
    *,
    title: Optional[str] = None,
    description: Optional[str] = None,
) -> Optional[str]:
    """Conservatively classify work arrangement ('Hybrid', 'Remote', 'On-site', or None)."""
    raw_cleaned = _NEGATED_WORK_MODE_RE.sub(" ", (raw_work_mode or "").strip())
    if raw_cleaned:
        if any(p.search(raw_cleaned) for p in _HYBRID_PATTERNS):
            return "Hybrid"
        raw_remote = any(p.search(raw_cleaned) for p in _REMOTE_PATTERNS)
        raw_onsite = any(p.search(raw_cleaned) for p in _ONSITE_PATTERNS)
        if raw_remote and not raw_onsite:
            return "Remote"
        if raw_onsite and not raw_remote:
            return "On-site"
        if raw_remote and raw_onsite:
            return None

    combined = "\n".join(part for part in (title or "", description or "") if part and part.strip())
    if not combined:
        return None

    # Neutralize negated statements (e.g., "not remote", "no remote option") before scanning
    cleaned_text = _NEGATED_WORK_MODE_RE.sub(" ", combined)

    has_hybrid = any(p.search(cleaned_text) for p in _HYBRID_PATTERNS)
    if has_hybrid:
        return "Hybrid"

    has_remote = any(p.search(cleaned_text) for p in _REMOTE_PATTERNS)
    has_onsite = any(p.search(cleaned_text) for p in _ONSITE_PATTERNS)

    if has_remote and has_onsite:
        return None
    if has_remote:
        return "Remote"
    if has_onsite:
        return "On-site"
    return None


def extract_verified_salary_metadata(
    raw: dict[str, Any],
    *,
    country: Optional[str] = None,
    title: Optional[str] = None,
    description: Optional[str] = None,
    has_salary: bool = False,
) -> tuple[Optional[str], Optional[SalaryPeriod]]:
    """Derive verified salary currency and explicit-only salary period without guessing."""
    if not has_salary:
        return None, None

    combined_text = "\n".join(
        part for part in (title or "", description or "") if isinstance(part, str) and part.strip()
    )

    # 1. Currency: prefer explicit valid ISO code on raw item, else verified country endpoint
    currency: Optional[str] = None
    explicit_raw_curr = raw.get("salary_currency") or raw.get("currency")
    if isinstance(explicit_raw_curr, str):
        cand = explicit_raw_curr.strip().upper()
        if len(cand) == 3 and cand.isalpha():
            currency = cand

    if currency is None and isinstance(country, str) and country.strip():
        mapped = ADZUNA_COUNTRY_CURRENCY_MAP.get(country.strip().lower())
        if mapped:
            detected_currencies = {
                code for code, pat in _CURRENCY_TEXT_INDICATORS if pat.search(combined_text)
            }
            if _BARE_DOLLAR_RE.search(combined_text) and mapped not in _DOLLAR_COUNTRY_CURRENCIES:
                detected_currencies.add("USD")
            # Preserve mapped country currency unless explicit text currencies contradict it
            if not detected_currencies or detected_currencies == {mapped}:
                currency = mapped

    # 2. Period: explicit raw period fields or unambiguous explicit text cues only (never guess annual)
    period: Optional[SalaryPeriod] = None
    explicit_raw_period = raw.get("salary_period") or raw.get("pay_period")
    if isinstance(explicit_raw_period, str) and explicit_raw_period.strip():
        cleaned_period = (
            explicit_raw_period.strip().lower().replace(" ", "_").replace("-", "_")
        )
        period = _EXPLICIT_PERIOD_MAP.get(cleaned_period)

    if period is None and combined_text:
        matched_periods = {
            per
            for per, patterns in _PERIOD_TEXT_PATTERNS.items()
            if any(pat.search(combined_text) for pat in patterns)
        }
        if len(matched_periods) == 1:
            period = next(iter(matched_periods))

    return currency, period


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
    country: Optional[str] = None,
    fetched_at: Optional[datetime] = None,
) -> tuple[Optional[JobPosting], list[str]]:
    """Convert one raw Adzuna job dict into a validated ``JobPosting``.

    Uses verified endpoint metadata for currency and explicit-only evidence for
    pay period and work mode; never fabricates unstated fields.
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

    description_text = raw.get("description") if isinstance(raw.get("description"), str) else None
    has_salary = salary_min is not None or salary_max is not None
    salary_currency, salary_period = extract_verified_salary_metadata(
        raw,
        country=country,
        title=title.strip(),
        description=description_text,
        has_salary=has_salary,
    )
    work_mode = detect_work_mode(
        raw.get("work_mode") if isinstance(raw.get("work_mode"), str) else None,
        title=title.strip(),
        description=description_text,
    )

    salary_is_predicted = _parse_predicted_flag(raw.get("salary_is_predicted"))
    if has_salary and salary_is_predicted:
        warnings.append(
            "Some Adzuna postings contain predicted salaries (salary_is_predicted=1) rather than employer-disclosed pay."
        )

    if has_salary and (salary_currency is None or salary_period is None):
        warnings.append(
            "Some Adzuna postings include salary amounts without explicit currency or pay-period metadata; unverified fields remain None rather than guessed."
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
        description=description_text,
        posted_at=_parse_iso_datetime(raw.get("created")),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency=salary_currency,
        salary_period=salary_period,
        salary_is_predicted=salary_is_predicted,
        employment_type=_extract_employment_type(raw),
        work_mode=work_mode,
        original_url=raw.get("redirect_url") if isinstance(raw.get("redirect_url"), str) else None,
        fetched_at=fetched_at or datetime.now(timezone.utc),
    )
    return posting, warnings
