"""Conservative, transparent compensation normalization and statistics engine.

Strict analytical rules:
1. Never mix currencies and never invent exchange rates.
2. Never mix salary periods and never guess an unknown salary period.
3. Strictly separate employer-disclosed salaries (salary_is_predicted=False) from
   Adzuna-predicted salaries (salary_is_predicted=True) and unknown provenance
   (salary_is_predicted=None).
4. Normalize known periods to annual using explicitly documented multipliers:
   - annual: x 1
   - monthly: x 12
   - weekly: x 52
   - hourly: x (hours_per_work_week * work_weeks_per_year)
5. Use posting-level midpoint ``(min + max) / 2`` only when BOTH endpoints exist.
   Single-endpoint postings are tracked as incomplete ranges and excluded from
   midpoint distribution statistics.
6. Percentiles (25th, 50th/median, 75th) use exact linear interpolation (Type 7,
   matching NumPy/Excel PERCENTILE.INC) over sorted observations.
"""

from __future__ import annotations

from collections import Counter
from typing import Optional

from app.models.analysis import CompensationMetrics
from app.models.postings import JobPosting

_PERIOD_ALIASES: dict[str, str] = {
    "annual": "annual",
    "annually": "annual",
    "year": "annual",
    "yearly": "annual",
    "per_year": "annual",
    "pa": "annual",
    "monthly": "monthly",
    "month": "monthly",
    "per_month": "monthly",
    "weekly": "weekly",
    "week": "weekly",
    "per_week": "weekly",
    "hourly": "hourly",
    "hour": "hourly",
    "per_hour": "hourly",
}


def normalize_salary_period(raw_period: Optional[str]) -> Optional[str]:
    """Map known period strings to canonical ('annual'|'monthly'|'weekly'|'hourly') or None."""
    if not raw_period or not isinstance(raw_period, str):
        return None
    cleaned = raw_period.strip().lower().replace(" ", "_").replace("-", "_")
    return _PERIOD_ALIASES.get(cleaned)


def normalize_currency_code(raw_currency: Optional[str]) -> Optional[str]:
    """Normalize a 3-letter ISO currency code without guessing unstated currencies."""
    if not raw_currency or not isinstance(raw_currency, str):
        return None
    cleaned = raw_currency.strip().upper()
    if len(cleaned) == 3 and cleaned.isalpha():
        return cleaned
    return None


def annualize_amount(
    amount: float,
    period: str,
    *,
    hours_per_work_week: float = 40.0,
    work_weeks_per_year: float = 52.0,
) -> float:
    """Convert a known-period salary amount into an annual figure."""
    if period == "annual":
        return float(amount)
    if period == "monthly":
        return float(amount) * 12.0
    if period == "weekly":
        return float(amount) * 52.0
    if period == "hourly":
        return float(amount) * hours_per_work_week * work_weeks_per_year
    raise ValueError(f"Unsupported salary period: {period}")


def linear_percentile(sorted_values: list[float], percentile: float) -> float:
    """Deterministic linear-interpolation percentile (R-7 / Excel PERCENTILE.INC).

    For ``n`` sorted values and ``p`` in ``[0, 100]``:
      rank = (p / 100) * (n - 1)
      lower = floor(rank), upper = ceil(rank)
      value = v[lower] + (rank - lower) * (v[upper] - v[lower])
    """
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    if len(sorted_values) == 1:
        return float(sorted_values[0])

    rank = (percentile / 100.0) * (len(sorted_values) - 1)
    lower_idx = int(rank)
    upper_idx = min(lower_idx + 1, len(sorted_values) - 1)
    weight = rank - lower_idx
    return float(
        sorted_values[lower_idx]
        + weight * (sorted_values[upper_idx] - sorted_values[lower_idx])
    )


def calculate_compensation_metrics(
    postings: list[JobPosting],
    *,
    requested_currency: Optional[str] = None,
    hours_per_work_week: float = 40.0,
    work_weeks_per_year: float = 52.0,
) -> CompensationMetrics:
    """Compute conservative, single-currency annual compensation statistics."""
    total = len(postings)
    target_currency = normalize_currency_code(requested_currency)

    employer_disclosed_count = 0
    predicted_salary_count = 0
    unknown_provenance_count = 0
    no_salary_count = 0

    # First pass: classify salary provenance & detect known currencies among disclosed salaries
    disclosed_candidates: list[JobPosting] = []
    known_disclosed_currencies: Counter[str] = Counter()

    for posting in postings:
        has_any_salary = posting.salary_min is not None or posting.salary_max is not None
        if not has_any_salary:
            no_salary_count += 1
            continue

        if posting.salary_is_predicted is True:
            predicted_salary_count += 1
            continue
        if posting.salary_is_predicted is None:
            unknown_provenance_count += 1
            continue

        # Explicitly employer-disclosed (salary_is_predicted is False)
        employer_disclosed_count += 1
        disclosed_candidates.append(posting)
        curr = normalize_currency_code(posting.salary_currency)
        if curr:
            known_disclosed_currencies[curr] += 1

    # Determine single reporting currency without inventing exchange rates
    reporting_currency = target_currency
    if reporting_currency is None and known_disclosed_currencies:
        # Pick the most frequent known currency (tie-break alphabetically)
        reporting_currency = sorted(
            known_disclosed_currencies.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )[0][0]

    excluded_unknown_currency = 0
    excluded_incompatible_currency = 0
    excluded_unknown_period = 0
    incomplete_range_count = 0

    comparable_midpoints: list[float] = []
    comparable_evidence_ids: list[str] = []
    used_hourly = False
    used_monthly = False
    used_weekly = False

    for posting in disclosed_candidates:
        curr = normalize_currency_code(posting.salary_currency)
        if curr is None:
            excluded_unknown_currency += 1
            continue
        if reporting_currency is not None and curr != reporting_currency:
            excluded_incompatible_currency += 1
            continue

        period = normalize_salary_period(posting.salary_period)
        if period is None:
            excluded_unknown_period += 1
            continue

        # Incomplete salary range (only min or only max)
        if posting.salary_min is None or posting.salary_max is None:
            incomplete_range_count += 1
            continue

        if period == "hourly":
            used_hourly = True
        elif period == "monthly":
            used_monthly = True
        elif period == "weekly":
            used_weekly = True

        annual_min = annualize_amount(
            posting.salary_min,
            period,
            hours_per_work_week=hours_per_work_week,
            work_weeks_per_year=work_weeks_per_year,
        )
        annual_max = annualize_amount(
            posting.salary_max,
            period,
            hours_per_work_week=hours_per_work_week,
            work_weeks_per_year=work_weeks_per_year,
        )
        midpoint = (annual_min + annual_max) / 2.0
        comparable_midpoints.append(midpoint)
        comparable_evidence_ids.append(posting.posting_id)

    disclosure_rate_pct = (
        round((employer_disclosed_count / total) * 100.0, 2) if total > 0 else 0.0
    )

    assumptions: list[str] = [
        "Percentile method: linear interpolation (Type 7) over posting-level annual midpoints (min + max) / 2."
    ]
    if used_monthly:
        assumptions.append("Monthly salaries annualized via amount * 12.")
    if used_weekly:
        assumptions.append("Weekly salaries annualized via amount * 52.")
    if used_hourly:
        assumptions.append(
            f"Hourly salaries annualized via amount * {hours_per_work_week:g} hours/week * "
            f"{work_weeks_per_year:g} weeks/year."
        )

    notes: list[str] = []
    if predicted_salary_count > 0:
        notes.append(
            f"Excluded {predicted_salary_count} Adzuna-predicted salary posting(s) from "
            "employer-disclosed compensation statistics."
        )
    if unknown_provenance_count > 0:
        notes.append(
            f"Excluded {unknown_provenance_count} salary posting(s) with unknown provenance "
            "(salary_is_predicted not provided)."
        )
    if excluded_unknown_currency > 0:
        notes.append(
            f"Excluded {excluded_unknown_currency} disclosed salary posting(s) because "
            "currency was not explicitly provided."
        )
    if excluded_incompatible_currency > 0:
        notes.append(
            f"Excluded {excluded_incompatible_currency} disclosed salary posting(s) in a "
            f"different currency than {reporting_currency} (no exchange rates invented)."
        )
    if excluded_unknown_period > 0:
        notes.append(
            f"Excluded {excluded_unknown_period} disclosed salary posting(s) because "
            "salary period (annual/monthly/weekly/hourly) was unknown."
        )
    if incomplete_range_count > 0:
        notes.append(
            f"Excluded {incomplete_range_count} single-endpoint salary posting(s) from midpoint "
            "distribution statistics (counted in employer disclosure rate only)."
        )

    excluded_total = (
        predicted_salary_count
        + unknown_provenance_count
        + excluded_unknown_currency
        + excluded_incompatible_currency
        + excluded_unknown_period
        + incomplete_range_count
    )

    if not comparable_midpoints:
        if total == 0:
            notes.append("No job postings were available for compensation analysis.")
        else:
            notes.append(
                "No comparable employer-disclosed salary observations with known currency, "
                "known salary period, and complete min/max range were available; salary "
                "statistics were intentionally left empty rather than guessed."
            )
        return CompensationMetrics(
            reporting_currency=reporting_currency,
            reporting_period="annual",
            disclosed_count=employer_disclosed_count,
            employer_disclosed_count=employer_disclosed_count,
            predicted_salary_count=predicted_salary_count,
            unknown_provenance_count=unknown_provenance_count,
            no_salary_count=no_salary_count,
            total_postings=total,
            disclosure_rate_pct=disclosure_rate_pct,
            valid_comparable_count=0,
            incomplete_range_count=incomplete_range_count,
            excluded_incompatible_count=excluded_total,
            excluded_unknown_currency_count=excluded_unknown_currency,
            excluded_incompatible_currency_count=excluded_incompatible_currency,
            excluded_unknown_period_count=excluded_unknown_period,
            excluded_predicted_count=predicted_salary_count,
            excluded_unknown_provenance_count=unknown_provenance_count,
            assumptions=assumptions,
            normalization_notes=notes,
            evidence_ids=[],
        )

    sorted_vals = sorted(comparable_midpoints)
    min_sal = round(sorted_vals[0], 2)
    max_sal = round(sorted_vals[-1], 2)
    p25 = round(linear_percentile(sorted_vals, 25.0), 2)
    median = round(linear_percentile(sorted_vals, 50.0), 2)
    p75 = round(linear_percentile(sorted_vals, 75.0), 2)

    return CompensationMetrics(
        reporting_currency=reporting_currency,
        reporting_period="annual",
        disclosed_count=employer_disclosed_count,
        employer_disclosed_count=employer_disclosed_count,
        predicted_salary_count=predicted_salary_count,
        unknown_provenance_count=unknown_provenance_count,
        no_salary_count=no_salary_count,
        total_postings=total,
        disclosure_rate_pct=disclosure_rate_pct,
        valid_comparable_count=len(sorted_vals),
        incomplete_range_count=incomplete_range_count,
        min_salary=min_sal,
        p25_salary=p25,
        median_salary=median,
        p75_salary=p75,
        max_salary=max_sal,
        middle_50_range=[p25, p75],
        percentile_method="linear_interpolation",
        excluded_incompatible_count=excluded_total,
        excluded_unknown_currency_count=excluded_unknown_currency,
        excluded_incompatible_currency_count=excluded_incompatible_currency,
        excluded_unknown_period_count=excluded_unknown_period,
        excluded_predicted_count=predicted_salary_count,
        excluded_unknown_provenance_count=unknown_provenance_count,
        assumptions=assumptions,
        normalization_notes=notes,
        evidence_ids=comparable_evidence_ids,
    )
