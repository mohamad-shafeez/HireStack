"""Deterministic posting batching for parallel LangGraph Send execution."""

from __future__ import annotations

from typing import Any

from app.models.analysis import AnalysisBatchInfo
from app.models.postings import JobPosting


def create_analysis_batches(
    postings: list[JobPosting] | list[dict[str, Any]],
    batch_size: int = 50,
    run_id: str = "run",
) -> list[tuple[AnalysisBatchInfo, list[dict[str, Any]]]]:
    """Split collected postings into ordered batches never exceeding ``batch_size``.

    - Returns an empty list when ``postings`` is empty (avoids spawning idle workers).
    - Guarantees unique ``batch_id``, monotonic ``batch_index``, and deduplicated
      ``posting_id`` ordering within the split.
    - Works identically for <=200 postings and >200 postings (e.g., 500 -> 10 x 50).
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    if not postings:
        return []

    serialized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in postings:
        data = item.model_dump(mode="json") if isinstance(item, JobPosting) else dict(item)
        pid = str(data.get("posting_id") or "").strip()
        if pid and pid in seen_ids:
            continue
        if pid:
            seen_ids.add(pid)
        serialized.append(data)

    batches: list[tuple[AnalysisBatchInfo, list[dict[str, Any]]]] = []
    for batch_index, start in enumerate(range(0, len(serialized), batch_size)):
        chunk = serialized[start : start + batch_size]
        posting_ids = [str(p.get("posting_id", "")) for p in chunk]
        info = AnalysisBatchInfo(
            batch_id=f"{run_id}-batch-{batch_index + 1:03d}",
            batch_index=batch_index,
            posting_ids=posting_ids,
            posting_count=len(chunk),
            status="pending",
        )
        batches.append((info, chunk))

    return batches
