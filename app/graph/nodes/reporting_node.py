"""Batch 5 LangGraph nodes: LangGraph Store preferences, Feature A, Feature B, MarketBrief synthesis & persistence."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from langgraph.store.base import BaseStore

from app.core.config import Settings
from app.graph.state import AgentState
from app.models.analysis import MarketMetrics, TitleWorkModeSlice
from app.models.market_brief import JobDescriptionOutput, MarketBrief
from app.models.postings import JobPosting
from app.models.requests import HiringRequest
from app.models.search import SearchPlan
from app.services.analysis.breakdown import compute_title_and_work_mode_breakdown
from app.services.llm.factory import ScoutLLMClient
from app.services.memory.store import DEFAULT_USER_ID, resolve_effective_currency
from app.services.reporting.brief_generator import generate_validated_market_brief
from app.services.reporting.jd_audit import build_job_description_output
from app.services.reporting.markdown_renderer import render_brief_markdown
from app.storage.database import DatabaseManager

logger = logging.getLogger("talent_market_scout.graph.reporting_node")


def _trace_event(node: str, status: str, detail: str) -> dict[str, Any]:
    return {
        "node": node,
        "status": status,
        "detail": detail,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def make_resolve_preferences_node(
    store: Optional[BaseStore],
    user_id: str = DEFAULT_USER_ID,
) -> Callable[[AgentState], dict[str, Any]]:
    """Node: Read/update LangGraph Store for cross-run user preferences (e.g., preferred currency)."""

    def resolve_preferences_node(state: AgentState) -> dict[str, Any]:
        orig = dict(state.get("original_request") or {})
        explicit_currency = orig.get("currency")
        effective_currency, loaded_from_store = resolve_effective_currency(
            explicit_currency=explicit_currency,
            store=store,
            user_id=user_id,
        )

        # If a preference was loaded from LangGraph Store and the current request omitted currency,
        # propagate effective_currency so both Batch 4 compensation and Batch 5 reporting honor it.
        updated_request = dict(orig)
        if effective_currency and not updated_request.get("currency"):
            updated_request["currency"] = effective_currency

        updates: dict[str, Any] = {
            "original_request": updated_request,
            "effective_currency": effective_currency,
            "currency_loaded_from_store": loaded_from_store,
        }
        raw_norm = state.get("normalized_request")
        if isinstance(raw_norm, dict) and effective_currency and not raw_norm.get("currency"):
            updated_norm = dict(raw_norm)
            updated_norm["currency"] = effective_currency
            updates["normalized_request"] = updated_norm

        detail = (
            f"Loaded preferred currency '{effective_currency}' from LangGraph Store."
            if loaded_from_store
            else (
                f"Saved explicit currency '{effective_currency}' to LangGraph Store."
                if effective_currency
                else "No explicit or stored reporting currency preference."
            )
        )
        updates["execution_trace"] = [_trace_event("resolve_preferences", "completed", detail)]
        return updates

    return resolve_preferences_node


def make_build_breakdown_node(settings: Settings) -> Callable[[AgentState], dict[str, Any]]:
    """Node: Compute Feature A Title-Variant & Work-Mode Breakdown (pure Python, zero API/LLM calls)."""

    def build_breakdown_node(state: AgentState) -> dict[str, Any]:
        postings = [JobPosting.model_validate(p) for p in (state.get("postings") or [])]
        raw_plan = state.get("search_plan")
        search_plan = SearchPlan.model_validate(raw_plan) if raw_plan else None
        effective_currency = state.get("effective_currency") or (
            (state.get("original_request") or {}).get("currency")
        )

        slices = compute_title_and_work_mode_breakdown(
            postings,
            search_plan=search_plan,
            requested_currency=effective_currency,
            hours_per_work_week=settings.hours_per_work_week,
            work_weeks_per_year=settings.work_weeks_per_year,
        )
        serialized = [s.model_dump(mode="json") for s in slices]

        # Attach breakdown to MarketMetrics snapshot as well
        updated_metrics = dict(state.get("market_metrics") or {})
        if updated_metrics:
            updated_metrics["title_and_work_mode_breakdown"] = serialized

        return {
            "title_and_work_mode_breakdown": serialized,
            "market_metrics": updated_metrics or state.get("market_metrics"),
            "execution_trace": [
                _trace_event(
                    "build_breakdown",
                    "completed",
                    f"Computed {len(serialized)} deterministic title-variant & work-mode breakdown slice(s).",
                )
            ],
        }

    return build_breakdown_node


def make_build_job_description_node(
    llm_client: ScoutLLMClient,
) -> Callable[[AgentState], dict[str, Any]]:
    """Node: Compute Feature B Client-Ready Job Ad Lead (Mode 1) or Existing JD Audit (Mode 2)."""

    def build_job_description_node(state: AgentState) -> dict[str, Any]:
        request = HiringRequest.model_validate(state["original_request"])
        metrics = MarketMetrics.model_validate(state["market_metrics"])
        raw_plan = state.get("search_plan")
        search_plan = SearchPlan.model_validate(raw_plan) if raw_plan else None
        slices = [
            TitleWorkModeSlice.model_validate(s)
            for s in (state.get("title_and_work_mode_breakdown") or [])
        ]

        from app.services.reporting.recommendations import build_hiring_recommendations

        recommendations = build_hiring_recommendations(
            primary_title=request.role,
            metrics=metrics,
            search_plan=search_plan,
            breakdown=slices,
        )

        jd_output = build_job_description_output(
            request=request,
            metrics=metrics,
            recommendations=recommendations,
            breakdown=slices,
            llm_client=llm_client,
        )

        return {
            "job_description": jd_output.model_dump(mode="json"),
            "execution_trace": [
                _trace_event(
                    "build_job_description",
                    "completed",
                    f"Generated Feature B output (mode={jd_output.mode}).",
                )
            ],
        }

    return build_job_description_node


def make_synthesize_brief_node(
    llm_client: ScoutLLMClient,
    settings: Settings,
) -> Callable[[AgentState], dict[str, Any]]:
    """Node: Synthesize and validate the final Pydantic MarketBrief with retry/fallback."""

    def synthesize_brief_node(state: AgentState) -> dict[str, Any]:
        run_id = state.get("run_id", "unknown")
        request = HiringRequest.model_validate(state["original_request"])
        metrics = MarketMetrics.model_validate(state["market_metrics"])
        postings = [JobPosting.model_validate(p) for p in (state.get("postings") or [])]
        raw_plan = state.get("search_plan")
        search_plan = SearchPlan.model_validate(raw_plan) if raw_plan else None
        slices = [
            TitleWorkModeSlice.model_validate(s)
            for s in (state.get("title_and_work_mode_breakdown") or [])
        ]
        raw_jd = state.get("job_description")
        jd_output = JobDescriptionOutput.model_validate(raw_jd) if raw_jd else None

        asked_questions: list[str] = []
        for entry in state.get("clarification_history") or []:
            if isinstance(entry, dict):
                for q in entry.get("questions") or []:
                    if isinstance(q, str) and q.strip() and q not in asked_questions:
                        asked_questions.append(q)
        for q in state.get("clarification_questions") or []:
            if isinstance(q, str) and q.strip() and q not in asked_questions:
                asked_questions.append(q)

        brief, gen_warnings = generate_validated_market_brief(
            run_id=run_id,
            request=request,
            metrics=metrics,
            postings=postings,
            search_plan=search_plan,
            breakdown=slices,
            job_description=jd_output,
            clarification_questions=asked_questions,
            clarification_answers=list(state.get("clarification_answers") or []),
            search_limitations=list(state.get("search_limitations") or []),
            failed_batch_ids=list(state.get("failed_batch_ids") or []),
            effective_currency=state.get("effective_currency"),
            currency_loaded_from_store=bool(state.get("currency_loaded_from_store", False)),
            llm_client=llm_client,
            settings=settings,
        )

        return {
            "market_brief": brief.model_dump(mode="json"),
            "report_status": brief.report_status,
            "generation_mechanism": brief.generation_mechanism,
            "evidence_references": [r.model_dump(mode="json") for r in brief.evidence_references],
            "warnings": gen_warnings,
            "execution_trace": [
                _trace_event(
                    "synthesize_brief",
                    brief.report_status,
                    f"Synthesized validated MarketBrief (status={brief.report_status}, mechanism={brief.generation_mechanism}).",
                )
            ],
        }

    return synthesize_brief_node


def make_render_and_persist_report_node(
    db_manager: Optional[DatabaseManager] = None,
) -> Callable[[AgentState], dict[str, Any]]:
    """Node: Render deterministic Markdown from validated MarketBrief and persist idempotently to SQLite."""

    def render_and_persist_report_node(state: AgentState) -> dict[str, Any]:
        run_id = state.get("run_id", "unknown")
        brief = MarketBrief.model_validate(state["market_brief"])
        markdown_text = render_brief_markdown(brief)

        if db_manager is not None:
            try:
                db_manager.save_run_report(
                    run_id=run_id,
                    brief=brief,
                    markdown_text=markdown_text,
                )
            except Exception as exc:
                logger.warning("Could not persist report to SQLite for run %s: %s", run_id, exc)

        final_run_status = brief.report_status
        return {
            "markdown_report": markdown_text,
            "report_status": brief.report_status,
            "run_status": final_run_status,
            "execution_trace": [
                _trace_event(
                    "render_and_persist_report",
                    "completed",
                    f"Rendered JSON & Markdown ({len(markdown_text)} chars) and persisted report for run '{run_id}'.",
                )
            ],
        }

    return render_and_persist_report_node
