"""Centralized skill alias normalization and deterministic per-posting skill counting."""

from __future__ import annotations

import re
from typing import Callable, Optional

from app.models.analysis import BatchAnalysisResult, SkillFrequency
from app.models.postings import JobPosting

# Centralized alias map for genuine spelling/formatting variants ONLY.
# Distinct technologies (e.g., React vs React Native, Python vs PyTorch, Java vs JavaScript)
# are intentionally kept strictly separate.
SKILL_ALIAS_MAP: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgre sql": "PostgreSQL",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "node js": "Node.js",
    "javascript": "JavaScript",
    "java script": "JavaScript",
    "ecmascript": "JavaScript",
    "typescript": "TypeScript",
    "type script": "TypeScript",
    "python": "Python",
    "python3": "Python",
    "python 3": "Python",
    "pytorch": "PyTorch",
    "py torch": "PyTorch",
    "tensorflow": "TensorFlow",
    "tensor flow": "TensorFlow",
    "scikit learn": "Scikit-learn",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "react js": "React",
    "react native": "React Native",
    "react-native": "React Native",
    "nextjs": "Next.js",
    "next.js": "Next.js",
    "next js": "Next.js",
    "vuejs": "Vue.js",
    "vue.js": "Vue.js",
    "vue": "Vue.js",
    "sql": "SQL",
    "mysql": "MySQL",
    "my sql": "MySQL",
    "mssql": "SQL Server",
    "ms sql": "SQL Server",
    "sql server": "SQL Server",
    "microsoft sql server": "SQL Server",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms power bi": "Power BI",
    "tableau": "Tableau",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "git": "Git",
    "fastapi": "FastAPI",
    "fast api": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "pyspark": "PySpark",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "big query": "BigQuery",
    "mongodb": "MongoDB",
    "mongo db": "MongoDB",
    "redis": "Redis",
    "graphql": "GraphQL",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "restful apis": "REST APIs",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "java": "Java",
    "c#": "C#",
    "csharp": "C#",
    "c++": "C++",
    "c/c++": "C/C++",
    "ai": "AI",
    "artificial intelligence": "AI",
    "agile": "Agile",
    "analytics": "Analytics",
    "golang": "Go",
    "looker": "Looker",
    "etl": "ETL",
    "statistics": "Statistics",
    "machine learning": "Machine Learning",
    "data visualization": "Data Visualization",
}

_SPACE_RE = re.compile(r"\s+")


def normalize_skill_name(raw_skill: str) -> Optional[str]:
    """Normalize a single extracted skill string into a canonical name."""
    if not raw_skill or not isinstance(raw_skill, str):
        return None
    cleaned = _SPACE_RE.sub(" ", raw_skill).strip().strip(".,;:")
    if not cleaned:
        return None

    lookup_key = cleaned.lower()
    if lookup_key in SKILL_ALIAS_MAP:
        return SKILL_ALIAS_MAP[lookup_key]

    # Secondary lookup stripping hyphens/dots only when unambiguous
    compact_key = lookup_key.replace("-", " ")
    if compact_key in SKILL_ALIAS_MAP:
        return SKILL_ALIAS_MAP[compact_key]

    return cleaned


def _skill_display_rank(label: str) -> tuple[int, int, int, str]:
    """Rank skill display strings so capitalized/canonical casing wins over lowercase."""
    has_upper = 1 if any(ch.isupper() for ch in label) else 0
    starts_upper = 1 if label[:1].isupper() else 0
    mixed_or_short_acronym = 1 if (not label.isupper() or len(label) <= 4) else 0
    return (has_upper, starts_upper, mixed_or_short_acronym, label)


def aggregate_skills(
    valid_postings: list[JobPosting],
    batch_results: list[BatchAnalysisResult],
    *,
    confidence_resolver: Optional[Callable[[int, float], str]] = None,
) -> tuple[list[SkillFrequency], float, list[str]]:
    """Aggregate normalized skills across completed batches deterministically.

    Rules enforced:
    - Each skill is counted **at most once per posting**.
    - Unknown or hallucinated ``posting_id``s not in ``valid_postings`` are rejected.
    - Duplicate ``posting_id``s appearing in multiple batches are counted once.
    - Denominator for skill percentage is ``len(valid_postings)`` (all relevant postings).
    - Returns ``(ranked_skill_frequencies, skill_extraction_coverage_pct, warnings)``.
    """
    valid_ids = {p.posting_id for p in valid_postings}
    total_postings = len(valid_postings)
    warnings: list[str] = []

    if total_postings == 0:
        return [], 0.0, warnings

    # Track unique posting_ids covered by successful batches & per-posting case-folded skill keys
    analyzed_posting_ids: set[str] = set()
    posting_to_skill_keys: dict[str, set[str]] = {}
    key_to_display: dict[str, str] = {}
    rejected_unknown_ids: set[str] = set()

    # Sort deterministically by batch_index then batch_id
    ordered_batches = sorted(batch_results, key=lambda b: (b.batch_index, b.batch_id))

    for batch in ordered_batches:
        if batch.status != "completed":
            continue

        batch_valid_ids = {pid for pid in batch.posting_ids if pid in valid_ids}
        analyzed_posting_ids.update(batch_valid_ids)

        for extraction in batch.extracted_skills:
            pid = extraction.posting_id
            if pid not in valid_ids or (batch_valid_ids and pid not in batch_valid_ids):
                rejected_unknown_ids.add(pid)
                continue

            analyzed_posting_ids.add(pid)
            skill_set = posting_to_skill_keys.setdefault(pid, set())
            for raw_skill in extraction.skills:
                canonical = normalize_skill_name(raw_skill)
                if canonical:
                    skill_key = canonical.lower()
                    skill_set.add(skill_key)
                    existing_display = key_to_display.get(skill_key)
                    if existing_display is None or _skill_display_rank(canonical) > _skill_display_rank(existing_display):
                        key_to_display[skill_key] = canonical

    if rejected_unknown_ids:
        warnings.append(
            f"Discarded {len(rejected_unknown_ids)} skill extraction record(s) with "
            "unrecognized posting IDs not present in the retained dataset."
        )

    analyzed_count = len(analyzed_posting_ids)
    coverage_pct = round((analyzed_count / total_postings) * 100.0, 2) if total_postings > 0 else 0.0

    # Invert posting_to_skill_keys -> canonical_skill -> sorted unique posting_ids
    skill_to_evidence: dict[str, list[str]] = {}
    for pid in sorted(posting_to_skill_keys.keys()):
        for skill_key in sorted(posting_to_skill_keys[pid]):
            skill_to_evidence.setdefault(key_to_display[skill_key], []).append(pid)

    frequencies: list[SkillFrequency] = []
    for skill, evidence_ids in sorted(
        skill_to_evidence.items(),
        key=lambda item: (-len(item[1]), item[0].lower()),
    ):
        count = len(evidence_ids)
        pct = round((count / total_postings) * 100.0, 2)
        conf_label = (
            confidence_resolver(count, coverage_pct)
            if confidence_resolver is not None
            else None
        )
        frequencies.append(
            SkillFrequency(
                skill=skill,
                posting_count=count,
                total_postings=total_postings,
                analyzed_postings_count=analyzed_count,
                percentage=pct,
                confidence=conf_label,
                evidence_ids=evidence_ids,
            )
        )

    return frequencies, coverage_pct, warnings
