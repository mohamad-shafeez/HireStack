"""LangGraph StateGraph construction, checkpointer, and Store wiring for HireStack."""

from __future__ import annotations

from typing import Any, Optional

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore

from app.core.config import Settings, get_settings
from app.graph.nodes import (
    approve_search_plan_node,
    clarify_with_user_node,
    initialize_run_node,
    make_aggregate_analysis_node,
    make_analyze_skill_batch_node,
    make_assess_clarity_node,
    make_broaden_search_node,
    make_build_breakdown_node,
    make_build_job_description_node,
    make_check_coverage_node,
    make_execute_search_tools_node,
    make_finalize_analysis_node,
    make_finalize_search_node,
    make_generate_search_plan_node,
    make_mark_unresolved_node,
    make_prepare_analysis_node,
    make_prepare_search_node,
    make_process_search_results_node,
    make_render_and_persist_report_node,
    make_resolve_preferences_node,
    make_search_agent_node,
    make_synthesize_brief_node,
    mark_plan_rejected_node,
    mark_search_ready_node,
)
from app.graph.routing import (
    make_dispatch_analysis_batches,
    make_route_after_clarity_check,
    make_route_after_coverage_check,
    route_after_broaden_search,
    route_after_finalize_search,
    route_after_plan_approval,
    route_after_search_agent,
)
from app.graph.state import AgentState
from app.services.job_search.adzuna_client import AdzunaClient, JobsAPIClient
from app.services.llm.factory import ScoutLLMClient, create_llm_client
from app.services.memory.store import create_preference_store
from app.storage.database import DatabaseManager
from app.tools.job_search_tool import create_search_jobs_tool


def build_thread_config(
    thread_id: str,
    *,
    max_concurrency: Optional[int] = None,
) -> dict[str, Any]:
    """Build the LangGraph runnable config bound to a specific ``thread_id`` and concurrency cap."""
    cleaned = thread_id.strip()
    if not cleaned:
        raise ValueError("thread_id must be a non-empty string.")
    config: dict[str, Any] = {"configurable": {"thread_id": cleaned}}
    if max_concurrency is not None:
        config["max_concurrency"] = max_concurrency
    return config


def build_graph(
    checkpointer: Optional[BaseCheckpointSaver[Any]] = None,
    llm_client: Optional[ScoutLLMClient] = None,
    settings: Optional[Settings] = None,
    jobs_client: Optional[JobsAPIClient] = None,
    db_manager: Optional[DatabaseManager] = None,
    store: Optional[BaseStore] = None,
) -> Any:
    """Build and compile the HireStack LangGraph ``StateGraph`` (Batches 1–6).

    Flow:
    START -> initialize_run -> resolve_preferences (LangGraph Store) -> assess_clarity
    -> [HITL clarification / search plan approval] -> Batch 3 real job search
    -> Batch 4 parallel Send analysis -> Batch 5 breakdown (Feature A)
    -> job description lead/audit (Feature B) -> synthesize_brief (retry/fallback)
    -> render_and_persist_report (JSON + Markdown + SQLite) -> END.
    """
    active_settings = settings or get_settings()
    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    active_store = store if store is not None else create_preference_store()
    active_llm = llm_client if llm_client is not None else create_llm_client(active_settings)
    active_jobs_client = jobs_client if jobs_client is not None else AdzunaClient(active_settings)

    search_jobs_tool = create_search_jobs_tool(
        active_jobs_client,
        default_country=active_settings.adzuna_country,
    )
    search_tools = [search_jobs_tool]

    graph_builder = StateGraph(AgentState)

    # Batch 1, Batch 2 & Batch 5 preference resolution nodes
    graph_builder.add_node("initialize_run", initialize_run_node)
    graph_builder.add_node("resolve_preferences", make_resolve_preferences_node(active_store))
    graph_builder.add_node("assess_clarity", make_assess_clarity_node(active_llm))
    graph_builder.add_node("clarify_with_user", clarify_with_user_node)
    graph_builder.add_node(
        "mark_unresolved",
        make_mark_unresolved_node(active_settings.max_clarification_rounds),
    )
    graph_builder.add_node(
        "generate_search_plan",
        make_generate_search_plan_node(active_llm, active_settings),
    )
    graph_builder.add_node("approve_search_plan", approve_search_plan_node)
    graph_builder.add_node("mark_search_ready", mark_search_ready_node)
    graph_builder.add_node("mark_plan_rejected", mark_plan_rejected_node)

    # Batch 3 real job-search nodes
    graph_builder.add_node("prepare_search", make_prepare_search_node(active_settings))
    graph_builder.add_node(
        "search_agent",
        make_search_agent_node(active_llm, search_tools, active_settings),
    )
    graph_builder.add_node(
        "execute_search_tools",
        make_execute_search_tools_node(search_tools),
    )
    graph_builder.add_node(
        "process_search_results",
        make_process_search_results_node(db_manager=db_manager),
    )
    graph_builder.add_node(
        "check_coverage",
        make_check_coverage_node(active_settings),
    )
    graph_builder.add_node(
        "broaden_search",
        make_broaden_search_node(active_llm, active_settings),
    )
    graph_builder.add_node(
        "finalize_search",
        make_finalize_search_node(active_settings),
    )

    # Batch 4 parallel market-analysis nodes (LangGraph Send)
    graph_builder.add_node(
        "prepare_analysis",
        make_prepare_analysis_node(active_settings),
    )
    graph_builder.add_node(
        "analyze_skill_batch",
        make_analyze_skill_batch_node(active_llm, active_settings),
    )
    graph_builder.add_node(
        "aggregate_analysis",
        make_aggregate_analysis_node(active_settings),
    )
    graph_builder.add_node(
        "finalize_analysis",
        make_finalize_analysis_node(),
    )

    # Batch 5 Feature A, Feature B, validated MarketBrief synthesis & persistence nodes
    graph_builder.add_node(
        "build_breakdown",
        make_build_breakdown_node(active_settings),
    )
    graph_builder.add_node(
        "build_job_description",
        make_build_job_description_node(active_llm),
    )
    graph_builder.add_node(
        "synthesize_brief",
        make_synthesize_brief_node(active_llm, active_settings),
    )
    graph_builder.add_node(
        "render_and_persist_report",
        make_render_and_persist_report_node(db_manager=db_manager),
    )

    # Batch 1, Batch 2 & preference edges
    graph_builder.add_edge(START, "initialize_run")
    graph_builder.add_edge("initialize_run", "resolve_preferences")
    graph_builder.add_edge("resolve_preferences", "assess_clarity")

    graph_builder.add_conditional_edges(
        "assess_clarity",
        make_route_after_clarity_check(active_settings.max_clarification_rounds),
        {
            "generate_search_plan": "generate_search_plan",
            "clarify_with_user": "clarify_with_user",
            "mark_unresolved": "mark_unresolved",
        },
    )
    graph_builder.add_edge("clarify_with_user", "assess_clarity")
    graph_builder.add_edge("mark_unresolved", END)

    graph_builder.add_edge("generate_search_plan", "approve_search_plan")
    graph_builder.add_conditional_edges(
        "approve_search_plan",
        route_after_plan_approval,
        {
            "mark_search_ready": "mark_search_ready",
            "mark_plan_rejected": "mark_plan_rejected",
        },
    )
    graph_builder.add_edge("mark_plan_rejected", END)

    # Batch 3 edges
    graph_builder.add_edge("mark_search_ready", "prepare_search")
    graph_builder.add_edge("prepare_search", "search_agent")
    graph_builder.add_conditional_edges(
        "search_agent",
        route_after_search_agent,
        {
            "execute_search_tools": "execute_search_tools",
            "process_search_results": "process_search_results",
        },
    )
    graph_builder.add_edge("execute_search_tools", "search_agent")
    graph_builder.add_edge("process_search_results", "check_coverage")
    graph_builder.add_conditional_edges(
        "check_coverage",
        make_route_after_coverage_check(active_settings.max_search_expansions),
        {
            "broaden_search": "broaden_search",
            "finalize_search": "finalize_search",
        },
    )
    graph_builder.add_conditional_edges(
        "broaden_search",
        route_after_broaden_search,
        {
            "search_agent": "search_agent",
            "finalize_search": "finalize_search",
        },
    )

    # Batch 4 edges: finalize_search -> prepare_analysis -> LangGraph Send -> aggregate -> finalize
    graph_builder.add_conditional_edges(
        "finalize_search",
        route_after_finalize_search,
        {
            "prepare_analysis": "prepare_analysis",
            "end_search_failed": END,
        },
    )
    graph_builder.add_conditional_edges(
        "prepare_analysis",
        make_dispatch_analysis_batches(active_settings.analysis_batch_size),
        ["analyze_skill_batch", "aggregate_analysis"],
    )
    graph_builder.add_edge("analyze_skill_batch", "aggregate_analysis")
    graph_builder.add_edge("aggregate_analysis", "finalize_analysis")

    # Batch 5 edges: finalize_analysis -> breakdown -> job_description -> brief -> persist -> END
    graph_builder.add_edge("finalize_analysis", "build_breakdown")
    graph_builder.add_edge("build_breakdown", "build_job_description")
    graph_builder.add_edge("build_job_description", "synthesize_brief")
    graph_builder.add_edge("synthesize_brief", "render_and_persist_report")
    graph_builder.add_edge("render_and_persist_report", END)

    return graph_builder.compile(
        checkpointer=active_checkpointer,
        store=active_store,
    )
