"""Graph invocation, same-thread resumption, Glass-Box trace capture, and safe state projection."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Optional

from langgraph.types import Command

from app.core.config import Settings
from app.core.exceptions import (
    AppValidationError,
    ConfigurationError,
    LLMServiceError,
    RunNotFoundError,
    RunStateConflictError,
    WorkflowError,
)
from app.graph.builder import build_thread_config
from app.graph.state import create_initial_state
from app.models.analysis import TitleWorkModeSlice
from app.models.clarification import ClarificationAnswerPayload
from app.models.market_brief import JobDescriptionOutput, MarketBrief
from app.models.postings import JobPosting
from app.models.requests import HiringRequest
from app.models.runs import RunStateResponse
from app.models.search import SearchPlan, SearchPlanDecisionPayload
from app.models.trace import TraceEvent
from app.services.reporting.markdown_renderer import render_brief_markdown
from app.services.trace.recorder import TraceRecorder
from app.storage.database import DatabaseManager

logger = logging.getLogger("talent_market_scout.services.runs")


class RunManager:
    """Coordinates LangGraph runs, ``interrupt()`` inspection, ``Command(resume=...)``, and trace capture."""

    def __init__(
        self,
        graph: Any,
        settings: Settings,
        db_manager: Optional[DatabaseManager] = None,
    ) -> None:
        self._graph = graph
        self._settings = settings
        self._db_manager = db_manager
        self._known_runs: set[str] = set()
        self._trace_events: dict[str, list[TraceEvent]] = {}

    def _build_config(self, run_id: str) -> dict[str, Any]:
        return build_thread_config(
            run_id,
            max_concurrency=self._settings.analysis_max_concurrency,
        )

    def _merge_and_persist_trace(self, run_id: str, new_events: list[TraceEvent]) -> list[TraceEvent]:
        """Deduplicate by event_id, store in memory, and persist idempotently to SQLite."""
        existing = list(self._trace_events.get(run_id, []))
        seen = {ev.event_id for ev in existing}
        added: list[TraceEvent] = []
        for ev in new_events:
            if ev.event_id not in seen:
                existing.append(ev)
                seen.add(ev.event_id)
                added.append(ev)
        existing.sort(key=lambda e: (e.sequence, e.event_id))
        self._trace_events[run_id] = existing

        if self._db_manager is not None and added:
            try:
                self._db_manager.save_trace_events(run_id, added)
            except Exception as exc:
                logger.warning("Failed to persist trace events for run %s: %s", run_id, exc)
        return existing

    def _stream_graph(
        self,
        run_id: str,
        graph_input: Any,
        config: dict[str, Any],
        recorder: TraceRecorder,
    ) -> None:
        """Execute the compiled LangGraph via ``stream(stream_mode='updates')`` for real trace capture."""
        if hasattr(self._graph, "stream"):
            for chunk in self._graph.stream(graph_input, config=config, stream_mode="updates"):
                recorder.record_stream_chunk(chunk)
        else:
            self._graph.invoke(graph_input, config=config)

    def _extract_interrupt_payload(self, snapshot: Any) -> Optional[dict[str, Any]]:
        """Read the active LangGraph interrupt payload from a StateSnapshot, if paused."""
        tasks = getattr(snapshot, "tasks", None) or ()
        for task in tasks:
            interrupts = getattr(task, "interrupts", None) or ()
            if interrupts:
                value = getattr(interrupts[0], "value", None)
                if isinstance(value, dict):
                    return value
        return None

    def _project_snapshot(self, run_id: str, snapshot: Any) -> RunStateResponse:
        """Convert a LangGraph StateSnapshot into a safe public RunStateResponse."""
        values: dict[str, Any] = dict(getattr(snapshot, "values", None) or {})
        interrupt_payload = self._extract_interrupt_payload(snapshot)

        interruption_type: Optional[str] = None
        clarification_questions: list[str] = list(values.get("clarification_questions") or [])
        clarity_reason: Optional[str] = values.get("clarity_reason")
        missing_info: list[str] = list(values.get("missing_information") or [])
        raw_plan = values.get("search_plan")
        search_plan = SearchPlan.model_validate(raw_plan) if raw_plan else None
        run_status = str(values.get("run_status") or "initialized")

        raw_postings = list(values.get("postings") or [])
        collected_postings = [JobPosting.model_validate(p) for p in raw_postings]
        total_unique = int(values.get("total_unique_postings", len(collected_postings)))
        expansions_used = int(values.get("expansion_attempt_count", 0))

        analysis_batches = list(values.get("analysis_batches") or [])
        completed_batches = list(values.get("completed_batch_ids") or [])
        failed_batches = list(values.get("failed_batch_ids") or [])
        skill_coverage = float(values.get("skill_extraction_coverage", 0.0))
        analysis_limitations = list(values.get("analysis_limitations") or [])
        hiring_outlook = values.get("hiring_outlook")

        raw_brief = values.get("market_brief")
        market_brief = MarketBrief.model_validate(raw_brief) if raw_brief else None
        raw_breakdown = list(values.get("title_and_work_mode_breakdown") or [])
        breakdown_slices = [TitleWorkModeSlice.model_validate(s) for s in raw_breakdown]
        raw_jd = values.get("job_description")
        job_description = JobDescriptionOutput.model_validate(raw_jd) if raw_jd else None
        report_status = values.get("report_status")
        generation_mechanism = values.get("generation_mechanism")
        effective_currency = values.get("effective_currency")

        if interrupt_payload is not None:
            interruption_type = interrupt_payload.get("type")
            if interruption_type == "clarification":
                status_label = "waiting_for_clarification"
                clarification_questions = list(
                    interrupt_payload.get("questions") or clarification_questions
                )
                clarity_reason = interrupt_payload.get("reason") or clarity_reason
                missing_info = list(
                    interrupt_payload.get("missing_information") or missing_info
                )
                message = (
                    "Clarification needed before creating a search plan. "
                    "Please answer the questions below to continue."
                )
            elif interruption_type == "search_plan_approval":
                status_label = "waiting_for_search_plan_approval"
                if interrupt_payload.get("search_plan"):
                    search_plan = SearchPlan.model_validate(interrupt_payload["search_plan"])
                message = (
                    "Search plan generated. Review, edit if needed, and approve "
                    "to start searching real job postings."
                )
            else:
                status_label = run_status
                message = "Workflow is paused awaiting user input."
        else:
            status_label = run_status
            if run_status == "generated":
                outlook_label = (
                    hiring_outlook.get("classification", "N/A")
                    if isinstance(hiring_outlook, dict)
                    else "N/A"
                )
                message = (
                    f"Market brief generated from {total_unique} unique posting(s) "
                    f"(outlook: {outlook_label}). JSON and Markdown reports are ready."
                )
            elif run_status == "generated_with_limitations":
                message = (
                    f"Market brief generated with limitations from {total_unique} unique "
                    f"posting(s). Review Run Notes for data caveats."
                )
            elif run_status == "generated_with_fallback":
                message = (
                    f"Market brief generated via deterministic fallback from {total_unique} "
                    f"unique posting(s) after structured LLM synthesis failed."
                )
            elif run_status == "analysis_completed":
                outlook_label = (
                    hiring_outlook.get("classification", "N/A")
                    if isinstance(hiring_outlook, dict)
                    else "N/A"
                )
                message = (
                    f"Market analysis completed across {total_unique} unique posting(s) in "
                    f"{len(completed_batches)} batch(es) ({skill_coverage:.1f}% skill coverage; "
                    f"outlook: {outlook_label})."
                )
            elif run_status == "analysis_completed_with_limitations":
                message = (
                    f"Market analysis completed with limitations across {total_unique} unique "
                    f"posting(s) ({len(completed_batches)} completed, {len(failed_batches)} failed batch(es))."
                )
            elif run_status == "search_completed":
                message = (
                    f"Job search completed: collected {total_unique} unique relevant posting(s) "
                    f"using {expansions_used} expansion attempt(s)."
                )
            elif run_status == "search_completed_with_limitations":
                message = (
                    f"Job search completed with limitations: {total_unique} unique relevant "
                    f"posting(s) collected after {expansions_used} expansion attempt(s)."
                )
            elif run_status == "search_failed":
                message = (
                    "Job search failed due to upstream API errors. Zero postings were fabricated."
                )
            elif run_status == "ready_for_search":
                message = "Search plan approved and ready for job search."
            elif run_status == "needs_refinement":
                message = (
                    "The request remained ambiguous after the maximum clarification rounds. "
                    "Please start a new run with a more specific role and location."
                )
            elif run_status == "search_plan_rejected":
                reason = values.get("search_plan_rejection_reason")
                message = (
                    f"Search plan rejected: {reason}"
                    if reason
                    else "Search plan was rejected by the user."
                )
            else:
                message = f"Run status: {run_status}."

        trace_events = list(self._trace_events.get(run_id, []))
        if not trace_events and self._db_manager is not None:
            trace_events = self._db_manager.get_trace_events(run_id)

        return RunStateResponse(
            run_id=run_id,
            status=status_label,
            interruption_type=interruption_type,  # type: ignore[arg-type]
            clarification_questions=clarification_questions if interruption_type == "clarification" else [],
            clarification_round=int(values.get("clarification_round", 0)),
            max_clarification_rounds=self._settings.max_clarification_rounds,
            clarity_reason=clarity_reason,
            missing_information=missing_info,
            search_plan=search_plan,
            search_plan_status=values.get("search_plan_status"),
            search_status=values.get("search_status"),
            fetched_posting_count=int(values.get("fetched_posting_count", 0)),
            total_unique_postings=total_unique,
            duplicate_count=int(values.get("duplicate_count", 0)),
            irrelevant_count=int(values.get("irrelevant_count", 0)),
            expansion_attempt_count=expansions_used,
            max_search_expansions=self._settings.max_search_expansions,
            executed_search_queries=list(values.get("executed_search_queries") or []),
            search_limitations=list(values.get("search_limitations") or []),
            collected_postings=collected_postings,
            analysis_status=values.get("analysis_status"),
            analysis_total_batches=len(analysis_batches),
            analysis_completed_batches=len(completed_batches),
            analysis_failed_batches=len(failed_batches),
            skill_extraction_coverage_pct=skill_coverage,
            analysis_limitations=analysis_limitations,
            hiring_outlook=hiring_outlook,
            effective_currency=effective_currency,
            report_status=report_status,
            generation_mechanism=generation_mechanism,
            market_brief_available=market_brief is not None,
            market_brief=market_brief,
            title_and_work_mode_breakdown=breakdown_slices,
            job_description=job_description,
            trace_events=trace_events,
            message=message,
            warnings=list(values.get("warnings") or []),
            execution_trace=list(values.get("execution_trace") or []),
        )

    def _get_existing_snapshot(self, run_id: str) -> Any:
        """Fetch an existing thread snapshot or raise RunNotFoundError."""
        config = self._build_config(run_id)
        snapshot = self._graph.get_state(config)
        values = getattr(snapshot, "values", None) or {}
        if run_id not in self._known_runs and not values:
            raise RunNotFoundError(
                f"Research run '{run_id}' was not found.",
                details={"run_id": run_id},
            )
        return snapshot

    def start_run(self, hiring_request: HiringRequest) -> RunStateResponse:
        """Create a unique run_id/thread_id and stream the LangGraph workflow."""
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        config = self._build_config(run_id)
        initial_state = create_initial_state(
            run_id=run_id,
            original_request=hiring_request.model_dump(mode="json"),
        )
        recorder = TraceRecorder(
            run_id=run_id,
            thread_id=run_id,
            starting_sequence=1,
            initial_state_snapshot=dict(initial_state),
            secret_values=self._settings.configured_secret_values(),
        )

        logger.info(
            "Starting run %s for role='%s', location='%s' (existing_jd_provided=%s).",
            run_id,
            hiring_request.role,
            hiring_request.location,
            bool(hiring_request.existing_jd),
        )

        try:
            self._stream_graph(run_id, initial_state, config, recorder)
        except (AppValidationError, ConfigurationError, LLMServiceError) as exc:
            recorder.record_failure(node_name="graph_runtime", error_message=str(exc))
            self._merge_and_persist_trace(run_id, recorder.events)
            raise
        except Exception as exc:
            recorder.record_failure(node_name="graph_runtime", error_message="Workflow execution failed.")
            self._merge_and_persist_trace(run_id, recorder.events)
            logger.exception("Graph execution failed while starting run %s.", run_id)
            raise WorkflowError("Failed to execute the research workflow.") from exc

        self._known_runs.add(run_id)
        self._merge_and_persist_trace(run_id, recorder.events)
        snapshot = self._graph.get_state(config)
        return self._project_snapshot(run_id, snapshot)

    def get_run(self, run_id: str) -> RunStateResponse:
        """Return the current safe state projection for an existing run."""
        snapshot = self._get_existing_snapshot(run_id)
        return self._project_snapshot(run_id, snapshot)

    def submit_clarification(
        self,
        run_id: str,
        payload: ClarificationAnswerPayload,
    ) -> RunStateResponse:
        """Resume a paused clarification interrupt on the exact same thread."""
        snapshot = self._get_existing_snapshot(run_id)
        interrupt_payload = self._extract_interrupt_payload(snapshot)

        if interrupt_payload is None:
            raise RunStateConflictError(
                f"Run '{run_id}' is not paused awaiting clarification.",
                details={"run_id": run_id, "current_status": snapshot.values.get("run_status")},
            )

        active_type = interrupt_payload.get("type")
        if active_type != "clarification":
            raise RunStateConflictError(
                f"Run '{run_id}' is paused for '{active_type}', not 'clarification'.",
                details={"run_id": run_id, "active_interruption_type": active_type},
            )

        expected_questions = interrupt_payload.get("questions") or []
        if len(payload.answers) != len(expected_questions):
            raise AppValidationError(
                f"Expected {len(expected_questions)} answer(s), received {len(payload.answers)}.",
                details={
                    "expected_count": len(expected_questions),
                    "received_count": len(payload.answers),
                },
            )

        existing_events = self._trace_events.get(run_id, [])
        recorder = TraceRecorder(
            run_id=run_id,
            thread_id=run_id,
            starting_sequence=len(existing_events) + 1,
            initial_state_snapshot=dict(getattr(snapshot, "values", None) or {}),
            secret_values=self._settings.configured_secret_values(),
        )
        recorder.record_resumption(
            interruption_type="clarification",
            summary=f"User resumed clarification interrupt with {len(payload.answers)} answer(s).",
            state_changes={"clarification_answers_submitted": {"before": 0, "after": len(payload.answers)}},
        )

        config = self._build_config(run_id)
        try:
            self._stream_graph(
                run_id,
                Command(resume=payload.model_dump(mode="json")),
                config,
                recorder,
            )
        except (AppValidationError, ConfigurationError, LLMServiceError) as exc:
            recorder.record_failure(node_name="clarify_with_user", error_message=str(exc))
            self._merge_and_persist_trace(run_id, recorder.events)
            raise
        except Exception as exc:
            recorder.record_failure(node_name="clarify_with_user", error_message="Clarification resumption failed.")
            self._merge_and_persist_trace(run_id, recorder.events)
            logger.exception("Failed resuming clarification for run %s.", run_id)
            raise WorkflowError("Failed to resume clarification workflow.") from exc

        self._merge_and_persist_trace(run_id, recorder.events)
        updated_snapshot = self._graph.get_state(config)
        return self._project_snapshot(run_id, updated_snapshot)

    def submit_search_plan_decision(
        self,
        run_id: str,
        payload: SearchPlanDecisionPayload,
    ) -> RunStateResponse:
        """Resume a paused search-plan approval interrupt on the exact same thread."""
        snapshot = self._get_existing_snapshot(run_id)
        interrupt_payload = self._extract_interrupt_payload(snapshot)

        if interrupt_payload is None:
            raise RunStateConflictError(
                f"Run '{run_id}' is not paused awaiting search-plan approval.",
                details={"run_id": run_id, "current_status": snapshot.values.get("run_status")},
            )

        active_type = interrupt_payload.get("type")
        if active_type != "search_plan_approval":
            raise RunStateConflictError(
                f"Run '{run_id}' is paused for '{active_type}', not 'search_plan_approval'.",
                details={"run_id": run_id, "active_interruption_type": active_type},
            )

        existing_events = self._trace_events.get(run_id, [])
        recorder = TraceRecorder(
            run_id=run_id,
            thread_id=run_id,
            starting_sequence=len(existing_events) + 1,
            initial_state_snapshot=dict(getattr(snapshot, "values", None) or {}),
            secret_values=self._settings.configured_secret_values(),
        )
        recorder.record_resumption(
            interruption_type="search_plan_approval",
            summary=f"User resumed search-plan approval interrupt with decision '{payload.action}'.",
            state_changes={"search_plan_decision": {"before": "pending", "after": payload.action}},
        )

        config = self._build_config(run_id)
        try:
            self._stream_graph(
                run_id,
                Command(resume=payload.model_dump(mode="json")),
                config,
                recorder,
            )
        except (AppValidationError, ConfigurationError, LLMServiceError) as exc:
            recorder.record_failure(node_name="approve_search_plan", error_message=str(exc))
            self._merge_and_persist_trace(run_id, recorder.events)
            raise
        except Exception as exc:
            recorder.record_failure(node_name="approve_search_plan", error_message="Search-plan resumption failed.")
            self._merge_and_persist_trace(run_id, recorder.events)
            logger.exception("Failed resuming search-plan approval for run %s.", run_id)
            raise WorkflowError("Failed to resume search-plan approval workflow.") from exc

        self._merge_and_persist_trace(run_id, recorder.events)
        updated_snapshot = self._graph.get_state(config)
        return self._project_snapshot(run_id, updated_snapshot)

    # --- Batch 5 & 6 Report, Evidence, Breakdown, JD & Trace Accessors ---

    def get_brief(self, run_id: str) -> MarketBrief:
        """Return the validated JSON MarketBrief for a completed run."""
        try:
            snapshot = self._get_existing_snapshot(run_id)
            values = dict(getattr(snapshot, "values", None) or {})
            raw_brief = values.get("market_brief")
            if raw_brief:
                return MarketBrief.model_validate(raw_brief)
        except RunNotFoundError:
            values = {}

        if self._db_manager is not None:
            saved = self._db_manager.get_run_report(run_id)
            if saved and saved.get("brief"):
                return MarketBrief.model_validate(saved["brief"])

        if not values:
            raise RunNotFoundError(
                f"Research run '{run_id}' was not found.",
                details={"run_id": run_id},
            )
        raise RunStateConflictError(
            f"Market brief is not yet available for run '{run_id}'.",
            details={"run_id": run_id, "current_status": values.get("run_status")},
        )

    def get_brief_markdown(self, run_id: str) -> str:
        """Return the deterministic Markdown brief for a completed run."""
        try:
            snapshot = self._get_existing_snapshot(run_id)
            values = dict(getattr(snapshot, "values", None) or {})
            markdown_text = values.get("markdown_report")
            if isinstance(markdown_text, str) and markdown_text.strip():
                return markdown_text
        except RunNotFoundError:
            pass

        if self._db_manager is not None:
            saved = self._db_manager.get_run_report(run_id)
            if saved and saved.get("markdown"):
                return str(saved["markdown"])

        brief = self.get_brief(run_id)
        return render_brief_markdown(brief)

    def get_evidence_posting(self, run_id: str, posting_id: str) -> JobPosting:
        """Return a single normalized JobPosting strictly scoped to ``run_id``."""
        try:
            snapshot = self._get_existing_snapshot(run_id)
            values = dict(getattr(snapshot, "values", None) or {})
            for raw in values.get("postings") or []:
                if isinstance(raw, dict) and str(raw.get("posting_id")) == posting_id:
                    return JobPosting.model_validate(raw)
        except RunNotFoundError:
            pass

        if self._db_manager is not None:
            found = self._db_manager.get_run_posting_by_id(run_id, posting_id)
            if found is not None:
                return found

        raise RunNotFoundError(
            f"Evidence posting '{posting_id}' was not found in run '{run_id}'.",
            details={"run_id": run_id, "posting_id": posting_id},
        )

    def get_evidence_postings(self, run_id: str, posting_ids: list[str]) -> list[JobPosting]:
        """Return exact normalized JobPostings strictly scoped to ``run_id`` for an insight/skill."""
        clean_ids = [pid.strip() for pid in posting_ids if pid and pid.strip()]
        if not clean_ids:
            return []

        found_by_id: dict[str, JobPosting] = {}
        run_exists = False

        try:
            snapshot = self._get_existing_snapshot(run_id)
            run_exists = True
            values = dict(getattr(snapshot, "values", None) or {})
            requested = set(clean_ids)
            for raw in values.get("postings") or []:
                if isinstance(raw, dict):
                    pid = str(raw.get("posting_id") or "")
                    if pid in requested:
                        found_by_id[pid] = JobPosting.model_validate(raw)
        except RunNotFoundError:
            pass

        missing = [pid for pid in clean_ids if pid not in found_by_id]
        if missing and self._db_manager is not None:
            for posting in self._db_manager.get_run_postings_by_ids(run_id, missing):
                found_by_id[posting.posting_id] = posting
                run_exists = True

        if not run_exists and self._db_manager is not None:
            if self._db_manager.get_run_report(run_id) is not None or self._db_manager.get_trace_events(run_id):
                run_exists = True

        if not run_exists:
            raise RunNotFoundError(
                f"Research run '{run_id}' was not found.",
                details={"run_id": run_id},
            )

        ordered: list[JobPosting] = []
        seen: set[str] = set()
        for pid in clean_ids:
            if pid in found_by_id and pid not in seen:
                ordered.append(found_by_id[pid])
                seen.add(pid)
        return ordered

    def get_trace(self, run_id: str) -> list[TraceEvent]:
        """Return Glass-Box TraceEvents for ``run_id`` (in-memory or persisted SQLite)."""
        if run_id in self._trace_events:
            return list(self._trace_events[run_id])

        if self._db_manager is not None:
            persisted = self._db_manager.get_trace_events(run_id)
            if persisted:
                return persisted

        # Confirm whether the run exists at all
        self._get_existing_snapshot(run_id)
        return []

    def get_market_breakdown(self, run_id: str) -> list[TitleWorkModeSlice]:
        """Return Feature A Title-Variant & Work-Mode Breakdown slices for ``run_id``."""
        snapshot = self._get_existing_snapshot(run_id)
        values = dict(getattr(snapshot, "values", None) or {})
        if values.get("market_brief") is None and not values.get("title_and_work_mode_breakdown"):
            raise RunStateConflictError(
                f"Market breakdown is not yet available for run '{run_id}'.",
                details={"run_id": run_id, "current_status": values.get("run_status")},
            )
        raw_slices = values.get("title_and_work_mode_breakdown")
        if raw_slices is not None:
            return [TitleWorkModeSlice.model_validate(s) for s in raw_slices]
        brief = self.get_brief(run_id)
        return list(brief.title_and_work_mode_breakdown)

    def get_job_description(self, run_id: str) -> JobDescriptionOutput:
        """Return Feature B Job Ad Lead or Market-Gap Audit output for ``run_id``."""
        snapshot = self._get_existing_snapshot(run_id)
        values = dict(getattr(snapshot, "values", None) or {})
        raw_jd = values.get("job_description")
        if raw_jd:
            return JobDescriptionOutput.model_validate(raw_jd)
        brief = self.get_brief(run_id)
        if brief.job_description is not None:
            return brief.job_description
        raise RunStateConflictError(
            f"Job description output is not yet available for run '{run_id}'.",
            details={"run_id": run_id, "current_status": values.get("run_status")},
        )
