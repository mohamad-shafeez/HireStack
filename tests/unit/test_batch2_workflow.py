"""Unit tests covering Batch 2 LangGraph HITL workflows (Tests A through G + Batch 3/4 regression)."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.core.config import Settings
from app.core.exceptions import ConfigurationError
from app.graph import build_graph, build_thread_config, create_initial_state
from app.models.requests import HiringRequest
from app.services.llm.factory import create_llm_client
from tests.fixtures.fake_jobs_client import FakeJobsAPIClient
from tests.fixtures.stub_llm import StubScoutLLMClient


def _get_interrupt_payload(graph, config) -> dict | None:
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def test_a_clear_request_skips_clarification_and_pauses_at_plan_approval() -> None:
    """Test A: 'Data Analyst, Bangalore' skips clarification and hits search-plan interrupt."""
    graph = build_graph(
        checkpointer=MemorySaver(),
        llm_client=StubScoutLLMClient(),
        jobs_client=FakeJobsAPIClient(),
    )
    config = build_thread_config("thread-clear-001")
    state = create_initial_state(
        run_id="thread-clear-001",
        original_request={"role": "Data Analyst", "location": "Bangalore"},
    )

    graph.invoke(state, config=config)
    interrupt_data = _get_interrupt_payload(graph, config)
    assert interrupt_data is not None
    assert interrupt_data["type"] == "search_plan_approval"
    assert interrupt_data["search_plan"]["primary_title"] == "Data Analyst"
    assert interrupt_data["search_plan"]["location"] == "Bangalore"

    snapshot = graph.get_state(config)
    assert snapshot.values["clarification_round"] == 0
    assert snapshot.values["is_request_clear"] is True


def test_b_and_g_ambiguous_request_clarifies_and_resumes_same_thread() -> None:
    """Test B & G: 'Engineer, Texas' pauses, resumes same thread, generates plan, approves, searches & analyses."""
    checkpointer = MemorySaver()
    settings = Settings(_env_file=None, min_relevant_postings=10)
    graph = build_graph(
        checkpointer=checkpointer,
        llm_client=StubScoutLLMClient(),
        jobs_client=FakeJobsAPIClient(default_count_per_query=6),
        settings=settings,
    )
    thread_id = "thread-ambiguous-001"
    config = build_thread_config(thread_id)
    state = create_initial_state(
        run_id=thread_id,
        original_request={"role": "Engineer", "location": "Texas"},
    )

    # Step 1: Start run -> pauses at clarification interrupt
    graph.invoke(state, config=config)
    clarify_interrupt = _get_interrupt_payload(graph, config)
    assert clarify_interrupt is not None
    assert clarify_interrupt["type"] == "clarification"
    assert 1 <= len(clarify_interrupt["questions"]) <= 3

    # Step 2: Resume SAME thread with answers
    graph.invoke(
        Command(resume={"answers": ["Software Engineer", "Austin, Texas"]}),
        config=config,
    )
    plan_interrupt = _get_interrupt_payload(graph, config)
    assert plan_interrupt is not None
    assert plan_interrupt["type"] == "search_plan_approval"
    assert plan_interrupt["search_plan"]["primary_title"] == "Software Engineer"
    assert plan_interrupt["search_plan"]["location"] == "Austin, Texas"

    mid_snapshot = graph.get_state(config)
    assert mid_snapshot.values["run_id"] == thread_id
    assert mid_snapshot.values["clarification_round"] == 1
    assert len(mid_snapshot.values["clarification_answers"]) == 2

    # Step 3: Resume SAME thread with approval -> runs Batch 3 search + Batch 4 analysis to completion
    graph.invoke(Command(resume={"action": "approve"}), config=config)
    final_snapshot = graph.get_state(config)
    assert final_snapshot.values["run_id"] == thread_id
    assert final_snapshot.values["search_status"] == "search_completed"
    assert final_snapshot.values["analysis_status"] in {"analysis_completed", "analysis_completed_with_limitations"}
    assert final_snapshot.values["run_status"] in {"generated", "generated_with_limitations"}
    assert final_snapshot.values["search_plan_status"] == "approved"
    assert final_snapshot.values["total_unique_postings"] >= 10
    assert final_snapshot.values["market_metrics"] is not None
    assert _get_interrupt_payload(graph, config) is None


def test_c_multiple_clarification_rounds_respect_max_limit() -> None:
    """Test C: Persistent ambiguity hits MAX_CLARIFICATION_ROUNDS and ends gracefully."""
    settings = Settings(_env_file=None, max_clarification_rounds=2)
    graph = build_graph(
        checkpointer=MemorySaver(),
        llm_client=StubScoutLLMClient(always_unclear=True),
        jobs_client=FakeJobsAPIClient(),
        settings=settings,
    )
    config = build_thread_config("thread-vague-cap")
    state = create_initial_state(
        run_id="thread-vague-cap",
        original_request={"role": "Engineer", "location": "Texas"},
    )

    # Round 1 pause
    graph.invoke(state, config=config)
    assert _get_interrupt_payload(graph, config)["type"] == "clarification"

    # Submit vague answers for Round 1 -> Round 2 pause
    graph.invoke(Command(resume={"answers": ["Not sure", "Anywhere"]}), config=config)
    round2_interrupt = _get_interrupt_payload(graph, config)
    assert round2_interrupt is not None
    assert round2_interrupt["type"] == "clarification"
    assert round2_interrupt["round"] == 2

    # Submit vague answers for Round 2 -> hits cap and terminates gracefully
    graph.invoke(Command(resume={"answers": ["Still unsure", "Maybe"]}), config=config)
    assert _get_interrupt_payload(graph, config) is None
    final_snapshot = graph.get_state(config)
    assert final_snapshot.values["clarification_round"] == 2
    assert final_snapshot.values["run_status"] == "needs_refinement"
    assert len(final_snapshot.values["warnings"]) >= 1


def test_d_and_e_edited_search_plan_replaces_original_plan() -> None:
    """Test D & E: Approving an edited plan stores the validated edited plan and runs search + analysis."""
    settings = Settings(_env_file=None, min_relevant_postings=10)
    graph = build_graph(
        checkpointer=MemorySaver(),
        llm_client=StubScoutLLMClient(),
        jobs_client=FakeJobsAPIClient(default_count_per_query=6),
        settings=settings,
    )
    config = build_thread_config("thread-edit-plan")
    state = create_initial_state(
        run_id="thread-edit-plan",
        original_request={"role": "Data Analyst", "location": "Bangalore"},
    )

    graph.invoke(state, config=config)
    assert _get_interrupt_payload(graph, config)["type"] == "search_plan_approval"

    edited = {
        "primary_title": "Senior Data Analyst",
        "alternative_titles": ["Product Data Analyst", "BI Analyst"],
        "location": "Bengaluru",
        "date_range_days": 14,
        "target_postings": 150,
        "search_keywords": ["SQL", "dbt"],
    }
    graph.invoke(
        Command(resume={"action": "approve", "edited_plan": edited}),
        config=config,
    )

    final_snapshot = graph.get_state(config)
    assert final_snapshot.values["search_status"] == "search_completed"
    assert final_snapshot.values["analysis_status"] in {"analysis_completed", "analysis_completed_with_limitations"}
    assert final_snapshot.values["run_status"] in {"generated", "generated_with_limitations"}
    assert final_snapshot.values["search_plan_status"] == "edited"
    assert final_snapshot.values["search_plan"]["primary_title"] == "Senior Data Analyst"
    assert final_snapshot.values["search_plan"]["date_range_days"] == 14
    assert final_snapshot.values["search_plan"]["target_postings"] == 150


def test_f_search_plan_rejection_terminates_gracefully() -> None:
    """Test F: Rejecting a search plan terminates with search_plan_rejected status."""
    graph = build_graph(
        checkpointer=MemorySaver(),
        llm_client=StubScoutLLMClient(),
        jobs_client=FakeJobsAPIClient(),
    )
    config = build_thread_config("thread-reject-plan")
    state = create_initial_state(
        run_id="thread-reject-plan",
        original_request={"role": "Data Analyst", "location": "Bangalore"},
    )

    graph.invoke(state, config=config)
    assert _get_interrupt_payload(graph, config)["type"] == "search_plan_approval"

    graph.invoke(
        Command(resume={"action": "reject", "reason": "Need Mumbai instead of Bangalore."}),
        config=config,
    )

    final_snapshot = graph.get_state(config)
    assert final_snapshot.values["run_status"] == "search_plan_rejected"
    assert final_snapshot.values["search_plan_status"] == "rejected"
    assert "Mumbai" in final_snapshot.values["search_plan_rejection_reason"]


def test_gemini_client_raises_configuration_error_when_credentials_missing() -> None:
    """App starts without keys, but live LLM call raises clear ConfigurationError."""
    settings = Settings(_env_file=None, llm_provider="gemini", llm_model=None, gemini_api_key=None)
    client = create_llm_client(settings)
    req = HiringRequest(role="Data Analyst", location="Bangalore")

    with pytest.raises(ConfigurationError) as exc_info:
        client.assess_clarity(req, [])
    assert exc_info.value.error_code == "CONFIGURATION_ERROR"
