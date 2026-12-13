"""LangGraph Batch 4 nodes: batch preparation, parallel Send skill extraction,
deterministic aggregation, confidence scoring, and hiring outlook classification.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Callable

from app.core.config import Settings
from app.graph.state import AgentState, BatchWorkerState
from app.models.analysis import BatchAnalysisResult, PostingSkillExtraction
from app.models.postings import JobPosting
from app.models.search import SearchPlan
from app.services.analysis.aggregation import aggregate_market_analysis, deduplicate_batch_results
from app.services.analysis.batching import create_analysis_batches
from app.services.llm.factory import ScoutLLMClient

logger = logging.getLogger("talent_market_scout.graph.analysis_node")


def make_prepare_analysis_node(settings: Settings) -> Callable[[AgentState], dict[str, Any]]:
    """Split collected postings into bounded batches ready for LangGraph Send dispatch."""

    def prepare_analysis_node(state: AgentState) -> dict[str, Any]:
        postings = list(state.get("postings") or [])
        run_id = state.get("run_id", "run")
        ref_dt = datetime.now(timezone.utc)
        now = ref_dt.isoformat()

        batch_pairs = create_analysis_batches(
            postings,
            batch_size=settings.analysis_batch_size,
            run_id=run_id,
        )
        batch_infos = [info.model_dump(mode="json") for info, _ in batch_pairs]

        summary = (
            f"Prepared {len(batch_infos)} analysis batch(es) across {len(postings)} "
            f"posting(s) (batch size: {settings.analysis_batch_size}, max concurrency: "
            f"{settings.analysis_max_concurrency})."
            if batch_infos
            else "Zero postings available; skipping parallel skill-extraction workers."
        )

        return {
            "analysis_batches": batch_infos,
            "analysis_reference_date": now,
            "analysis_status": "preparing_analysis",
            "run_status": "analyzing_market",
            "execution_trace": [
                {
                    "node": "prepare_analysis",
                    "status": "completed",
                    "timestamp": now,
                    "summary": summary,
                }
            ],
        }

    return prepare_analysis_node


def make_analyze_skill_batch_node(
    llm_client: ScoutLLMClient,
    settings: Settings,
) -> Callable[[BatchWorkerState], dict[str, Any]]:
    """Parallel LangGraph Send worker extracting skills for one bounded batch of postings.

    - Retries transient extraction failures up to ``settings.analysis_batch_max_retries``.
    - Strictly validates returned ``posting_id``s against the batch's own posting IDs,
      discarding hallucinated or unknown IDs with explicit warnings.
    - Never crashes the parent graph if a single batch fails: records a structured
      failed ``BatchAnalysisResult`` so deterministic demand & compensation analysis
      and other batches still complete cleanly.
    """

    def analyze_skill_batch_node(state: BatchWorkerState) -> dict[str, Any]:
        batch_id = state["batch_id"]
        batch_index = int(state["batch_index"])
        role = state.get("role", "")
        location = state.get("location", "")
        raw_postings = list(state.get("postings") or [])

        validated_postings = [JobPosting.model_validate(p) for p in raw_postings]
        expected_ids = [p.posting_id for p in validated_postings]
        expected_id_set = set(expected_ids)

        last_error: str | None = None
        max_attempts = 1 + max(0, settings.analysis_batch_max_retries)

        for attempt in range(1, max_attempts + 1):
            try:
                llm_output = llm_client.extract_skills_for_batch(
                    batch_id=batch_id,
                    postings=validated_postings,
                    role=role,
                    location=location,
                )

                valid_extractions: list[PostingSkillExtraction] = []
                discarded_ids: list[str] = []
                seen_pids: set[str] = set()

                for item in llm_output.extractions:
                    if item.posting_id not in expected_id_set:
                        discarded_ids.append(item.posting_id)
                        continue
                    if item.posting_id in seen_pids:
                        continue
                    seen_pids.add(item.posting_id)
                    valid_extractions.append(item)

                warnings: list[str] = []
                if discarded_ids:
                    warnings.append(
                        f"Batch {batch_id} discarded {len(discarded_ids)} hallucinated or "
                        "unknown posting_id(s) returned by the LLM."
                    )

                result = BatchAnalysisResult(
                    batch_id=batch_id,
                    batch_index=batch_index,
                    posting_ids=expected_ids,
                    posting_count=len(validated_postings),
                    status="completed",
                    extracted_skills=valid_extractions,
                    invalid_posting_ids_discarded=discarded_ids,
                    warnings=warnings,
                )
                return {
                    "batch_results": [result.model_dump(mode="json")],
                }
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                logger.warning(
                    "Skill extraction failed for %s (attempt %d/%d): %s",
                    batch_id,
                    attempt,
                    max_attempts,
                    last_error,
                )

        # All attempts exhausted -> record failed batch honestly without fabricating skills
        failed_result = BatchAnalysisResult(
            batch_id=batch_id,
            batch_index=batch_index,
            posting_ids=expected_ids,
            posting_count=len(validated_postings),
            status="failed",
            extracted_skills=[],
            error_message=last_error or "Unknown skill extraction failure.",
            warnings=[
                f"Skill extraction failed for {batch_id} ({len(validated_postings)} postings); "
                "no skills were fabricated for this batch."
            ],
        )
        return {
            "batch_results": [failed_result.model_dump(mode="json")],
        }

    return analyze_skill_batch_node


def make_aggregate_analysis_node(settings: Settings) -> Callable[[AgentState], dict[str, Any]]:
    """Merge parallel batch results and run deterministic demand, compensation,
    skills, confidence, and hiring-outlook engines."""

    def aggregate_analysis_node(state: AgentState) -> dict[str, Any]:
        raw_postings = list(state.get("postings") or [])
        postings = [JobPosting.model_validate(p) for p in raw_postings]

        raw_batch_results = list(state.get("batch_results") or [])
        parsed_batches = deduplicate_batch_results(
            [BatchAnalysisResult.model_validate(b) for b in raw_batch_results]
        )

        # Pull date_range_days from SearchPlan and requested currency from HiringRequest
        date_range_days = settings.search_date_range_days
        if state.get("search_plan"):
            plan = SearchPlan.model_validate(state["search_plan"])
            date_range_days = plan.date_range_days

        requested_currency = state.get("effective_currency")
        req_dict = state.get("normalized_request") or state.get("original_request") or {}
        if not requested_currency and isinstance(req_dict, dict):
            requested_currency = req_dict.get("currency")

        ref_str = state.get("analysis_reference_date")
        ref_dt = (
            datetime.fromisoformat(ref_str)
            if isinstance(ref_str, str) and ref_str
            else datetime.now(timezone.utc)
        )

        metrics = aggregate_market_analysis(
            postings=postings,
            batch_results=parsed_batches,
            date_range_days=date_range_days,
            requested_currency=requested_currency,
            reference_date=ref_dt,
            settings=settings,
        )

        completed_ids = [b.batch_id for b in parsed_batches if b.status == "completed"]
        failed_ids = [b.batch_id for b in parsed_batches if b.status != "completed"]

        conf_counts = Counter(ic.confidence for ic in metrics.insight_candidates)
        confidence_summary = {
            "High": conf_counts.get("High", 0),
            "Medium": conf_counts.get("Medium", 0),
            "Low": conf_counts.get("Low", 0),
        }

        now = datetime.now(timezone.utc).isoformat()
        return {
            "completed_batch_ids": completed_ids,
            "failed_batch_ids": failed_ids,
            "skill_extraction_coverage": metrics.skill_extraction_coverage_pct,
            "demand_metrics": metrics.demand.model_dump(mode="json"),
            "compensation_metrics": metrics.compensation.model_dump(mode="json"),
            "skill_frequencies": [sf.model_dump(mode="json") for sf in metrics.top_skills],
            "insight_candidates": [ic.model_dump(mode="json") for ic in metrics.insight_candidates],
            "confidence_summary": confidence_summary,
            "hiring_outlook": metrics.hiring_outlook,
            "market_metrics": metrics.model_dump(mode="json"),
            "analysis_warnings": metrics.warnings,
            "analysis_limitations": metrics.limitations,
            "assumptions": list(metrics.compensation.assumptions),
            "warnings": metrics.warnings,
            "analysis_status": "aggregating_analysis",
            "execution_trace": [
                {
                    "node": "aggregate_analysis",
                    "status": "completed",
                    "timestamp": now,
                    "summary": (
                        f"Aggregated {len(completed_ids)}/{len(parsed_batches)} batch(es) "
                        f"({metrics.skill_extraction_coverage_pct:.1f}% skill coverage), "
                        f"{len(metrics.top_skills)} canonical skill(s), and "
                        f"outlook='{metrics.hiring_outlook['classification'] if metrics.hiring_outlook else 'N/A'}'."
                    ),
                }
            ],
        }

    return aggregate_analysis_node


def make_finalize_analysis_node() -> Callable[[AgentState], dict[str, Any]]:
    """Set final Batch 4 analysis status honestly reflecting any failed batches or limitations."""

    def finalize_analysis_node(state: AgentState) -> dict[str, Any]:
        total_postings = int(state.get("total_unique_postings", 0))
        completed_ids = list(state.get("completed_batch_ids") or [])
        failed_ids = list(state.get("failed_batch_ids") or [])
        search_lims = list(state.get("search_limitations") or [])
        analysis_lims = list(state.get("analysis_limitations") or [])

        if total_postings > 0 and failed_ids and not completed_ids:
            # All skill batches failed, though deterministic demand/comp still ran
            final_status = "analysis_completed_with_limitations"
        elif failed_ids or search_lims or analysis_lims or total_postings == 0:
            final_status = "analysis_completed_with_limitations"
        else:
            final_status = "analysis_completed"

        now = datetime.now(timezone.utc).isoformat()
        return {
            "analysis_status": final_status,
            "run_status": final_status,
            "execution_trace": [
                {
                    "node": "finalize_analysis",
                    "status": "completed",
                    "timestamp": now,
                    "summary": (
                        f"Market analysis finished with status '{final_status}' "
                        f"({len(completed_ids)} completed batch(es), {len(failed_ids)} failed)."
                    ),
                }
            ],
        }

    return finalize_analysis_node
