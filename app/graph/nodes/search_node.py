"""LangGraph Batch 3 job-search nodes: model tool calling, ToolNode execution,
deduplication, relevance filtering, coverage checking, and bounded expansion.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from app.core.config import Settings
from app.graph.state import AgentState
from app.models.postings import JobPosting
from app.models.search import SearchAttempt, SearchPlan
from app.services.job_search.deduplication import deduplicate_postings
from app.services.job_search.relevance import filter_relevant_postings
from app.services.llm.factory import ScoutLLMClient
from app.storage.database import DatabaseManager

logger = logging.getLogger("talent_market_scout.graph.search_node")


def _build_search_agent_messages(
    search_plan: SearchPlan,
    active_queries: list[str],
    executed_queries: list[str],
    expansion_round: int,
) -> list[Any]:
    """Construct the initial prompt messages for one search pass."""
    system_prompt = (
        "You are HireStack's Job Search Agent. You have access to the `search_jobs` tool "
        "which queries the real Adzuna Jobs API.\n"
        "Rules:\n"
        "1. Call `search_jobs` for each planned query that has NOT already been executed.\n"
        "2. Always preserve the approved location and date_range_days.\n"
        "3. Do NOT repeat queries listed under already_executed_queries.\n"
        "4. Once all planned queries for this pass have been executed, stop calling tools "
        "and briefly confirm that the search pass is complete."
    )
    human_prompt = (
        f"Search pass: {'Initial search' if expansion_round == 0 else f'Expansion round {expansion_round}'}\n"
        f"Approved primary title: {search_plan.primary_title}\n"
        f"Approved location: {search_plan.location}\n"
        f"Date range (days): {search_plan.date_range_days}\n"
        f"Target postings: {search_plan.target_postings}\n"
        f"Queries to run in this pass: {', '.join(active_queries) if active_queries else 'None'}\n"
        f"Already executed queries (do NOT repeat): {', '.join(executed_queries) if executed_queries else 'None'}"
    )
    return [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]


def make_prepare_search_node(settings: Settings) -> Callable[[AgentState], dict[str, Any]]:
    """Initialize the initial search pass from the human-approved SearchPlan."""

    def prepare_search_node(state: AgentState) -> dict[str, Any]:
        plan = SearchPlan.model_validate(state["search_plan"])
        planned_queries = [plan.primary_title, *plan.alternative_titles]
        min_threshold = min(plan.target_postings, settings.min_relevant_postings)
        now = datetime.now(timezone.utc).isoformat()

        return {
            "active_search_queries": planned_queries,
            "search_messages": [],
            "search_tool_rounds": 0,
            "search_tool_call_count": 0,
            "minimum_posting_threshold": min_threshold,
            "search_status": "preparing_job_search",
            "run_status": "searching_jobs",
            "execution_trace": [
                {
                    "node": "prepare_search",
                    "status": "completed",
                    "timestamp": now,
                    "summary": (
                        f"Prepared initial search pass with {len(planned_queries)} planned query "
                        f"variant(s) in '{plan.location}' (minimum threshold: {min_threshold})."
                    ),
                }
            ],
        }

    return prepare_search_node


def _compact_search_messages_for_llm(messages: list[Any]) -> list[Any]:
    """Strip bulky raw posting arrays from ToolMessages before re-sending to the search LLM.

    Full posting payloads stay untouched inside AgentState['search_messages'] so
    process_search_results_node still ingests every normalized posting.
    """
    compacted: list[Any] = []
    for msg in messages:
        if not isinstance(msg, ToolMessage) or not isinstance(msg.content, str):
            compacted.append(msg)
            continue
        try:
            payload = json.loads(msg.content)
        except (TypeError, ValueError):
            compacted.append(msg)
            continue
        if not isinstance(payload, dict) or "postings" not in payload:
            compacted.append(msg)
            continue

        postings_list = payload.get("postings") or []
        summary_payload = {k: v for k, v in payload.items() if k != "postings"}
        summary_payload["postings_returned_count"] = (
            len(postings_list) if isinstance(postings_list, list) else 0
        )
        compacted.append(
            ToolMessage(
                content=json.dumps(summary_payload),
                tool_call_id=msg.tool_call_id,
                name=msg.name,
            )
        )
    return compacted


def make_search_agent_node(
    llm_client: ScoutLLMClient,
    tools: list[Any],
    settings: Settings,
) -> Callable[[AgentState], dict[str, Any]]:
    """Invoke the runtime LLM with bound LangChain @tool so the model decides tool calls."""

    def search_agent_node(state: AgentState) -> dict[str, Any]:
        plan = SearchPlan.model_validate(state["search_plan"])
        expansion_round = int(state.get("expansion_attempt_count", 0))
        active_queries = list(state.get("active_search_queries") or [])
        executed_queries = list(state.get("executed_search_queries") or [])
        executed_lower = {q.strip().lower() for q in executed_queries}

        messages = list(state.get("search_messages") or [])
        if not messages:
            messages = _build_search_agent_messages(
                search_plan=plan,
                active_queries=active_queries,
                executed_queries=executed_queries,
                expansion_round=expansion_round,
            )

        current_rounds = int(state.get("search_tool_rounds", 0))
        current_calls = int(state.get("search_tool_call_count", 0))

        # Guardrail: stop invoking tools if configured limits are reached
        if (
            current_rounds >= settings.max_search_tool_rounds
            or current_calls >= settings.max_search_tool_calls
        ):
            now = datetime.now(timezone.utc).isoformat()
            stop_msg = AIMessage(content="Search pass tool call limit reached; proceeding to processing.")
            return {
                "search_messages": messages + [stop_msg],
                "search_status": "processing_api_results",
                "execution_trace": [
                    {
                        "node": "search_agent",
                        "status": "completed",
                        "timestamp": now,
                        "summary": "Reached configured tool-call bound for this search pass.",
                    }
                ],
            }

        llm_messages = _compact_search_messages_for_llm(messages)
        ai_response = llm_client.invoke_search_agent(messages=llm_messages, tools=tools)

        # Filter out duplicate queries already executed in prior passes or calls
        raw_tool_calls = list(getattr(ai_response, "tool_calls", None) or [])
        filtered_calls = []
        seen_in_turn: set[str] = set()
        remaining_call_budget = max(0, settings.max_search_tool_calls - current_calls)

        for call in raw_tool_calls:
            args = call.get("args") or {}
            query_val = str(args.get("query") or "").strip().lower()
            if query_val and (query_val in executed_lower or query_val in seen_in_turn):
                continue
            if len(filtered_calls) >= remaining_call_budget:
                break
            if query_val:
                seen_in_turn.add(query_val)
            filtered_calls.append(call)

        if len(filtered_calls) != len(raw_tool_calls):
            ai_response = AIMessage(
                content=ai_response.content or "",
                tool_calls=filtered_calls,
            )

        now = datetime.now(timezone.utc).isoformat()
        call_count = len(filtered_calls)
        return {
            "search_messages": messages + [ai_response],
            "search_tool_rounds": current_rounds + 1,
            "search_status": "searching_job_postings" if call_count > 0 else "processing_api_results",
            "execution_trace": [
                {
                    "node": "search_agent",
                    "status": "completed",
                    "timestamp": now,
                    "summary": (
                        f"Model requested {call_count} search_jobs tool call(s) (round {current_rounds + 1})."
                        if call_count > 0
                        else "Model completed tool calls for this search pass."
                    ),
                }
            ],
        }

    return search_agent_node


def make_execute_search_tools_node(tools: list[Any]) -> Callable[[AgentState], dict[str, Any]]:
    """Execute model-requested tool calls through LangGraph's native ToolNode."""
    tool_node = ToolNode(tools, messages_key="search_messages")

    def execute_search_tools_node(state: AgentState) -> dict[str, Any]:
        existing_messages = list(state.get("search_messages") or [])
        tool_output = tool_node.invoke({"search_messages": existing_messages})
        new_tool_messages = list(tool_output.get("search_messages") or [])
        prior_calls = int(state.get("search_tool_call_count", 0))
        now = datetime.now(timezone.utc).isoformat()

        return {
            "search_messages": existing_messages + new_tool_messages,
            "search_tool_call_count": prior_calls + len(new_tool_messages),
            "search_status": "processing_api_results",
            "execution_trace": [
                {
                    "node": "execute_search_tools",
                    "status": "completed",
                    "timestamp": now,
                    "summary": f"Executed {len(new_tool_messages)} search_jobs tool call(s) via LangGraph ToolNode.",
                }
            ],
        }

    return execute_search_tools_node


def make_process_search_results_node(
    db_manager: Optional[DatabaseManager] = None,
) -> Callable[[AgentState], dict[str, Any]]:
    """Collect ToolMessage outputs, merge postings, deduplicate, and filter for relevance."""

    def process_search_results_node(state: AgentState) -> dict[str, Any]:
        run_id = state.get("run_id", "unknown")
        plan = SearchPlan.model_validate(state["search_plan"])
        expansion_round = int(state.get("expansion_attempt_count", 0))
        existing_attempts_count = len(state.get("search_attempts") or [])
        executed_queries = list(state.get("executed_search_queries") or [])
        executed_lower = {q.strip().lower() for q in executed_queries}

        # Existing relevant postings retained from earlier passes
        existing_postings = [
            JobPosting.model_validate(p) for p in (state.get("postings") or [])
        ]

        new_raw_postings: list[JobPosting] = []
        new_attempts: list[dict[str, Any]] = []
        new_warnings: list[str] = []
        new_api_errors: list[str] = []
        new_fetched_count = 0

        for msg in state.get("search_messages") or []:
            if not isinstance(msg, ToolMessage):
                continue
            try:
                payload = json.loads(msg.content) if isinstance(msg.content, str) else msg.content
            except (TypeError, ValueError):
                new_warnings.append("Encountered non-JSON tool message during search processing.")
                continue

            if not isinstance(payload, dict):
                continue

            query = str(payload.get("query") or plan.primary_title)
            if query.strip().lower() not in executed_lower:
                executed_lower.add(query.strip().lower())
                executed_queries.append(query.strip())

            raw_count = int(payload.get("raw_count") or 0)
            new_fetched_count += raw_count

            for w in payload.get("warnings") or []:
                if isinstance(w, str) and w.strip():
                    new_warnings.append(w.strip())

            error_msg = payload.get("error_message")
            if error_msg:
                new_api_errors.append(str(error_msg))

            parsed_postings = [
                JobPosting.model_validate(item)
                for item in (payload.get("postings") or [])
            ]
            new_raw_postings.extend(parsed_postings)

            attempt = SearchAttempt(
                attempt_number=existing_attempts_count + len(new_attempts) + 1,
                is_expansion=expansion_round > 0,
                expansion_round=expansion_round,
                query=query,
                location=str(payload.get("location") or plan.location),
                country=payload.get("country"),
                date_range_days=int(payload.get("date_range_days") or plan.date_range_days),
                pages_fetched=int(payload.get("pages_fetched") or 0),
                http_retries_used=int(payload.get("http_retries_used") or 0),
                raw_results_count=raw_count,
                unique_added_count=len(parsed_postings),
                status=str(payload.get("status") or "succeeded"),
                error_message=str(error_msg) if error_msg else None,
            )
            new_attempts.append(attempt.model_dump(mode="json"))

        # Combine prior retained postings with newly fetched postings and deduplicate conservatively
        combined_postings = existing_postings + new_raw_postings
        dedupe_result = deduplicate_postings(combined_postings)
        relevance_result = filter_relevant_postings(dedupe_result.unique_postings, plan)

        prior_fetched = int(state.get("fetched_posting_count", 0))
        prior_duplicates = int(state.get("duplicate_count", 0))
        prior_irrelevant = int(state.get("irrelevant_count", 0))
        prior_reasons = dict(state.get("relevance_rejection_reasons") or {})
        for reason_key, cnt in relevance_result.rejection_reasons.items():
            prior_reasons[reason_key] = prior_reasons.get(reason_key, 0) + cnt

        retained_serialized = [
            p.model_dump(mode="json") for p in relevance_result.retained_postings
        ]

        # Idempotent SQLite persistence when DatabaseManager is attached
        if db_manager is not None:
            db_manager.save_run_postings(run_id, relevance_result.retained_postings)
            if new_attempts:
                db_manager.save_search_attempts(
                    run_id,
                    [SearchAttempt.model_validate(a) for a in new_attempts],
                )

        now = datetime.now(timezone.utc).isoformat()
        return {
            "executed_search_queries": executed_queries,
            "search_attempts": new_attempts,
            "fetched_posting_count": prior_fetched + new_fetched_count,
            "duplicate_count": prior_duplicates + dedupe_result.duplicate_count,
            "irrelevant_count": prior_irrelevant + relevance_result.irrelevant_count,
            "relevance_rejection_reasons": prior_reasons,
            "postings": retained_serialized,
            "total_unique_postings": len(retained_serialized),
            "warnings": new_warnings,
            "api_error_details": new_api_errors,
            "search_status": "checking_search_coverage",
            "execution_trace": [
                {
                    "node": "process_search_results",
                    "status": "completed",
                    "timestamp": now,
                    "summary": (
                        f"Processed pass {expansion_round}: fetched {new_fetched_count}, "
                        f"removed {dedupe_result.duplicate_count} duplicate(s) and "
                        f"{relevance_result.irrelevant_count} irrelevant posting(s); "
                        f"{len(retained_serialized)} relevant unique posting(s) retained."
                    ),
                }
            ],
        }

    return process_search_results_node


def make_check_coverage_node(settings: Settings) -> Callable[[AgentState], dict[str, Any]]:
    """Evaluate whether collected relevant postings meet the configured threshold."""

    def check_coverage_node(state: AgentState) -> dict[str, Any]:
        total_unique = int(state.get("total_unique_postings", 0))
        threshold = int(state.get("minimum_posting_threshold", settings.min_relevant_postings))
        expansions_used = int(state.get("expansion_attempt_count", 0))
        max_expansions = settings.max_search_expansions
        now = datetime.now(timezone.utc).isoformat()

        if total_unique >= threshold:
            decision = "sufficient"
            summary = (
                f"Coverage sufficient: {total_unique} relevant unique postings "
                f"(threshold: {threshold})."
            )
        elif expansions_used < max_expansions:
            decision = "expand"
            summary = (
                f"Coverage insufficient ({total_unique}/{threshold}); "
                f"expansion {expansions_used + 1} of {max_expansions} permitted."
            )
        else:
            decision = "exhausted"
            summary = (
                f"Coverage still below threshold ({total_unique}/{threshold}) after "
                f"{expansions_used} expansion(s); stopping expansion."
            )

        return {
            "coverage_decision": decision,
            "search_status": "broadening_search" if decision == "expand" else "checking_search_coverage",
            "execution_trace": [
                {
                    "node": "check_coverage",
                    "status": "completed",
                    "timestamp": now,
                    "summary": summary,
                }
            ],
        }

    return check_coverage_node


def make_broaden_search_node(
    llm_client: ScoutLLMClient,
    settings: Settings,
) -> Callable[[AgentState], dict[str, Any]]:
    """Increment expansion_attempt_count and generate new, non-duplicate queries."""

    def broaden_search_node(state: AgentState) -> dict[str, Any]:
        plan = SearchPlan.model_validate(state["search_plan"])
        executed_queries = list(state.get("executed_search_queries") or [])
        executed_lower = {q.strip().lower() for q in executed_queries}
        next_expansion = int(state.get("expansion_attempt_count", 0)) + 1
        current_count = int(state.get("total_unique_postings", 0))
        threshold = int(state.get("minimum_posting_threshold", settings.min_relevant_postings))

        expansion_plan = llm_client.propose_search_expansion(
            search_plan=plan,
            executed_queries=executed_queries,
            current_count=current_count,
            target_count=threshold,
            expansion_round=next_expansion,
        )

        # Strictly remove any query that was already executed
        fresh_queries = [
            q for q in expansion_plan.additional_queries
            if q.strip().lower() not in executed_lower
        ]

        now = datetime.now(timezone.utc).isoformat()
        if not fresh_queries:
            limitation = (
                f"Expansion round {next_expansion} could not identify additional non-duplicate "
                f"relevant queries ({expansion_plan.rationale})."
            )
            return {
                "expansion_attempt_count": next_expansion,
                "active_search_queries": [],
                "search_messages": [],
                "search_tool_rounds": 0,
                "search_tool_call_count": 0,
                "search_limitations": [limitation],
                "execution_trace": [
                    {
                        "node": "broaden_search",
                        "status": "completed",
                        "timestamp": now,
                        "summary": limitation,
                    }
                ],
            }

        return {
            "expansion_attempt_count": next_expansion,
            "active_search_queries": fresh_queries,
            "search_messages": [],
            "search_tool_rounds": 0,
            "search_tool_call_count": 0,
            "search_status": "broadening_search",
            "execution_trace": [
                {
                    "node": "broaden_search",
                    "status": "completed",
                    "timestamp": now,
                    "summary": (
                        f"Expansion {next_expansion}: generated {len(fresh_queries)} new "
                        f"query variant(s): {', '.join(fresh_queries)}."
                    ),
                }
            ],
        }

    return broaden_search_node


def make_finalize_search_node(settings: Settings) -> Callable[[AgentState], dict[str, Any]]:
    """Finalize Batch 3 search status, honestly disclosing limitations or API failures."""

    def finalize_search_node(state: AgentState) -> dict[str, Any]:
        total_unique = int(state.get("total_unique_postings", 0))
        threshold = int(state.get("minimum_posting_threshold", settings.min_relevant_postings))
        expansions_used = int(state.get("expansion_attempt_count", 0))
        api_errors = list(state.get("api_error_details") or [])
        existing_limitations = list(state.get("search_limitations") or [])
        new_limitations: list[str] = []

        if total_unique == 0 and api_errors:
            final_status = "search_failed"
            new_limitations.append(
                "All job search requests failed; zero postings were collected (no postings were fabricated)."
            )
        elif total_unique < threshold or api_errors or existing_limitations:
            final_status = "search_completed_with_limitations"
            if total_unique < threshold:
                new_limitations.append(
                    f"Collected {total_unique} relevant unique posting(s) after "
                    f"{expansions_used} expansion attempt(s), below the target minimum of {threshold}."
                )
        else:
            final_status = "search_completed"

        now = datetime.now(timezone.utc).isoformat()
        return {
            "search_status": final_status,
            "run_status": final_status,
            "search_limitations": new_limitations,
            "warnings": new_limitations,
            "execution_trace": [
                {
                    "node": "finalize_search",
                    "status": "completed",
                    "timestamp": now,
                    "summary": (
                        f"Search finished with status '{final_status}' "
                        f"({total_unique} unique relevant postings retained)."
                    ),
                }
            ],
        }

    return finalize_search_node
