"""Real LangGraph execution-event capture, before/after state diffing, and secret sanitization.

Uses LangGraph's native ``graph.stream(..., stream_mode="updates")`` output to
record genuine node executions, ``__interrupt__`` pauses, ``Command(resume=...)``
resumptions, tool calls, search expansions, and parallel ``Send`` analysis workers.
Never fabricates timelines or durations, and strictly strips secrets and private JD text.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from app.models.trace import TraceEvent, TraceStatus, build_trace_event_id

# Only small, safe, auditable workflow fields are eligible for before/after state diffs.
SAFE_DIFF_FIELDS: tuple[str, ...] = (
    "run_status",
    "is_request_clear",
    "clarification_round",
    "search_plan_status",
    "search_status",
    "coverage_decision",
    "expansion_attempt_count",
    "search_tool_rounds",
    "search_tool_call_count",
    "fetched_posting_count",
    "total_unique_postings",
    "duplicate_count",
    "irrelevant_count",
    "analysis_status",
    "skill_extraction_coverage",
    "report_status",
    "generation_mechanism",
    "effective_currency",
    "currency_loaded_from_store",
)

# Keys that must NEVER appear anywhere in trace payloads.
_FORBIDDEN_KEY_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "app_key",
    "app_id",
    "secret",
    "token",
    "password",
    "existing_jd",
    "authorization",
    "credential",
)

_NODE_EVENT_TYPE_MAP: dict[str, str] = {
    "initialize_run": "request_intake",
    "resolve_preferences": "preferences_resolved",
    "assess_clarity": "clarity_assessment",
    "clarify_with_user": "clarification_step",
    "mark_unresolved": "run_unresolved",
    "build_search_plan": "search_plan_generated",
    "generate_search_plan": "search_plan_generated",
    "approve_search_plan": "search_plan_approval",
    "mark_search_ready": "search_plan_ready",
    "reject_search_plan": "search_plan_rejected",
    "mark_plan_rejected": "search_plan_rejected",
    "prepare_search": "search_prepared",
    "search_agent": "search_agent_step",
    "execute_search_tools": "tool_call",
    "process_search_results": "search_results_processed",
    "check_coverage": "coverage_checked",
    "broaden_search": "search_expansion",
    "finalize_search": "search_finalized",
    "prepare_analysis": "batch_dispatch",
    "analyze_skill_batch": "analysis_worker",
    "aggregate_analysis": "analysis_aggregated",
    "finalize_analysis": "analysis_finalized",
    "build_breakdown": "breakdown_generated",
    "build_job_description": "job_description_generated",
    "synthesize_brief": "brief_synthesized",
    "render_and_persist_report": "report_persisted",
}


def sanitize_trace_value(
    value: Any,
    *,
    secrets: Iterable[str] = (),
    max_str_len: int = 180,
) -> Any:
    """Sanitize a trace value so secrets, private JDs, and oversized blobs never leak."""
    if value is None or isinstance(value, (bool, int, float)):
        return value

    if isinstance(value, str):
        cleaned = value
        for secret in secrets:
            if secret and secret in cleaned:
                cleaned = cleaned.replace(secret, "[REDACTED]")
        if len(cleaned) > max_str_len:
            cleaned = cleaned[: max_str_len - 3] + "..."
        return cleaned

    if isinstance(value, list):
        return [sanitize_trace_value(v, secrets=secrets, max_str_len=max_str_len) for v in value[:12]]

    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            lower_key = key_str.lower()
            if any(bad in lower_key for bad in _FORBIDDEN_KEY_SUBSTRINGS):
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = sanitize_trace_value(v, secrets=secrets, max_str_len=max_str_len)
        return sanitized

    return sanitize_trace_value(str(value), secrets=secrets, max_str_len=max_str_len)


def _extract_safe_snapshot(state_values: dict[str, Any]) -> dict[str, Any]:
    return {field: state_values.get(field) for field in SAFE_DIFF_FIELDS if field in state_values}


def _compute_state_changes(
    before: dict[str, Any],
    delta: dict[str, Any],
    *,
    secrets: list[str],
) -> dict[str, dict[str, Any]]:
    changes: dict[str, dict[str, Any]] = {}
    for field in SAFE_DIFF_FIELDS:
        if field not in delta:
            continue
        old_val = before.get(field)
        new_val = delta.get(field)
        if old_val != new_val:
            changes[field] = {
                "before": sanitize_trace_value(old_val, secrets=secrets),
                "after": sanitize_trace_value(new_val, secrets=secrets),
            }
    return changes


def _extract_batch_and_postings(
    node_name: str,
    delta: dict[str, Any],
) -> tuple[Optional[str], list[str]]:
    batch_id: Optional[str] = None
    posting_ids: list[str] = []

    if node_name == "analyze_skill_batch":
        batch_results = delta.get("batch_results")
        if isinstance(batch_results, list) and batch_results:
            last_res = batch_results[-1]
            if isinstance(last_res, dict):
                batch_id = str(last_res.get("batch_id") or "") or None
                raw_ids = last_res.get("posting_ids") or []
                if isinstance(raw_ids, list):
                    posting_ids = [str(pid) for pid in raw_ids[:12]]
    elif node_name in {"process_search_results", "finalize_search"}:
        raw_postings = delta.get("postings")
        if isinstance(raw_postings, list):
            posting_ids = [
                str(p.get("posting_id"))
                for p in raw_postings[:12]
                if isinstance(p, dict) and p.get("posting_id")
            ]

    return batch_id, posting_ids


def _build_node_summary(
    node_name: str,
    delta: dict[str, Any],
    state_changes: dict[str, dict[str, Any]],
    batch_id: Optional[str],
    secrets: list[str],
) -> str:
    # Prefer the node's own latest recorded trace summary when present.
    node_traces = delta.get("execution_trace")
    if isinstance(node_traces, list) and node_traces:
        last_entry = node_traces[-1]
        if isinstance(last_entry, dict):
            detail = last_entry.get("detail") or last_entry.get("summary") or last_entry.get("event")
            if detail:
                return str(sanitize_trace_value(str(detail), secrets=secrets, max_str_len=240))

    if batch_id:
        return f"Executed parallel analysis worker for {batch_id}."

    if state_changes:
        parts = [f"{k}: {v['before']} -> {v['after']}" for k, v in list(state_changes.items())[:3]]
        return f"Executed '{node_name}' ({'; '.join(parts)})."

    return f"Executed LangGraph node '{node_name}'."


class TraceRecorder:
    """Captures real LangGraph execution events for a single run/thread invocation."""

    def __init__(
        self,
        *,
        run_id: str,
        thread_id: str,
        starting_sequence: int = 1,
        initial_state_snapshot: Optional[dict[str, Any]] = None,
        secret_values: Optional[list[str]] = None,
    ) -> None:
        self._run_id = run_id
        self._thread_id = thread_id
        self._sequence = max(1, starting_sequence)
        self._tracked_state: dict[str, Any] = _extract_safe_snapshot(initial_state_snapshot or {})
        self._secrets: list[str] = [s for s in (secret_values or []) if s]
        self._events: list[TraceEvent] = []
        self._last_mark: float = time.perf_counter()

    @property
    def events(self) -> list[TraceEvent]:
        return list(self._events)

    def _next_sequence(self) -> int:
        seq = self._sequence
        self._sequence += 1
        return seq

    def record_resumption(
        self,
        *,
        interruption_type: str,
        summary: str,
        state_changes: Optional[dict[str, dict[str, Any]]] = None,
    ) -> TraceEvent:
        """Record an explicit human-in-the-loop resumption event on Command(resume=...)."""
        seq = self._next_sequence()
        node_name = (
            "clarify_with_user"
            if interruption_type == "clarification"
            else "approve_search_plan"
        )
        event = TraceEvent(
            event_id=build_trace_event_id(
                run_id=self._run_id,
                sequence=seq,
                node_name=node_name,
                event_type="interrupt_resumed",
            ),
            run_id=self._run_id,
            thread_id=self._thread_id,
            sequence=seq,
            event_type="interrupt_resumed",
            node_name=node_name,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            status="resumed",
            duration_ms=None,
            state_changes=sanitize_trace_value(state_changes or {}, secrets=self._secrets),
            summary=str(sanitize_trace_value(summary, secrets=self._secrets, max_str_len=240)),
        )
        self._events.append(event)
        self._last_mark = time.perf_counter()
        return event

    def record_stream_chunk(self, chunk: Any) -> list[TraceEvent]:
        """Convert one LangGraph ``stream_mode='updates'`` chunk into TraceEvent(s)."""
        if not isinstance(chunk, dict):
            return []

        now_perf = time.perf_counter()
        elapsed_ms = round(max(0.0, (now_perf - self._last_mark) * 1000.0), 2)
        self._last_mark = now_perf
        now_utc = datetime.now(timezone.utc).isoformat()
        created: list[TraceEvent] = []

        for node_name, payload in chunk.items():
            if node_name == "__interrupt__":
                seq = self._next_sequence()
                interrupt_type = "human_input"
                if isinstance(payload, (list, tuple)) and payload:
                    val = getattr(payload[0], "value", None)
                    if isinstance(val, dict) and val.get("type"):
                        interrupt_type = str(val["type"])
                ev = TraceEvent(
                    event_id=build_trace_event_id(
                        run_id=self._run_id,
                        sequence=seq,
                        node_name=f"interrupt:{interrupt_type}",
                        event_type="interrupt_requested",
                    ),
                    run_id=self._run_id,
                    thread_id=self._thread_id,
                    sequence=seq,
                    event_type="interrupt_requested",
                    node_name=f"interrupt:{interrupt_type}",
                    timestamp_utc=now_utc,
                    status="interrupted",
                    duration_ms=None,
                    state_changes={},
                    summary=f"Workflow paused at LangGraph interrupt() for '{interrupt_type}'.",
                )
                self._events.append(ev)
                created.append(ev)
                continue

            delta = payload if isinstance(payload, dict) else {}
            state_changes = _compute_state_changes(
                self._tracked_state,
                delta,
                secrets=self._secrets,
            )
            for field, diff in state_changes.items():
                self._tracked_state[field] = diff["after"]

            batch_id, posting_ids = _extract_batch_and_postings(node_name, delta)
            event_type = _NODE_EVENT_TYPE_MAP.get(node_name, "node_executed")

            status: TraceStatus = "completed"
            if delta.get("run_status") in {"search_failed", "analysis_failed", "report_failed", "failed"}:
                status = "failed"
            elif node_name == "analyze_skill_batch" and delta.get("failed_batch_ids"):
                status = "failed"

            summary = _build_node_summary(
                node_name=node_name,
                delta=delta,
                state_changes=state_changes,
                batch_id=batch_id,
                secrets=self._secrets,
            )
            seq = self._next_sequence()
            ev = TraceEvent(
                event_id=build_trace_event_id(
                    run_id=self._run_id,
                    sequence=seq,
                    node_name=node_name,
                    event_type=event_type,
                    batch_id=batch_id,
                ),
                run_id=self._run_id,
                thread_id=self._thread_id,
                sequence=seq,
                event_type=event_type,
                node_name=node_name,
                timestamp_utc=now_utc,
                status=status,
                duration_ms=elapsed_ms if len(chunk) == 1 else None,
                state_changes=state_changes,
                summary=summary,
                batch_id=batch_id,
                posting_ids=posting_ids,
            )
            self._events.append(ev)
            created.append(ev)

        return created

    def record_failure(self, *, node_name: str, error_message: str) -> TraceEvent:
        """Record an explicit runtime failure event without leaking secrets."""
        seq = self._next_sequence()
        ev = TraceEvent(
            event_id=build_trace_event_id(
                run_id=self._run_id,
                sequence=seq,
                node_name=node_name,
                event_type="run_failed",
            ),
            run_id=self._run_id,
            thread_id=self._thread_id,
            sequence=seq,
            event_type="run_failed",
            node_name=node_name,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            status="failed",
            duration_ms=None,
            state_changes={},
            summary=str(sanitize_trace_value(error_message, secrets=self._secrets, max_str_len=240)),
        )
        self._events.append(ev)
        return ev
