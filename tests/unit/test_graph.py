"""Unit tests for LangGraph StateGraph compilation, invocation, and checkpointing."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.core.exceptions import AppValidationError
from app.graph import build_graph, build_thread_config, create_initial_state
from tests.fixtures.stub_llm import StubScoutLLMClient


def test_state_graph_compiles_with_default_memory_saver() -> None:
    graph = build_graph(llm_client=StubScoutLLMClient())
    assert graph is not None
    assert "initialize_run" in graph.nodes
    assert "assess_clarity" in graph.nodes
    assert "clarify_with_user" in graph.nodes
    assert "generate_search_plan" in graph.nodes
    assert "approve_search_plan" in graph.nodes


def test_initial_graph_invocation_and_checkpointer_persistence() -> None:
    checkpointer = MemorySaver()
    graph = build_graph(checkpointer=checkpointer, llm_client=StubScoutLLMClient())
    config = build_thread_config("run-test-001")

    initial_state = create_initial_state(
        run_id="run-test-001",
        original_request={
            "role": "Data Analyst",
            "location": "Bangalore",
            "currency": "inr",
        },
    )
    graph.invoke(initial_state, config=config)

    # Verify the checkpointer stored the thread snapshot under thread_id
    snapshot = graph.get_state(config)
    assert snapshot.values["run_id"] == "run-test-001"
    assert snapshot.values["normalized_request"]["role"] == "Data Analyst"
    assert snapshot.values["normalized_request"]["currency"] == "INR"
    assert snapshot.values["is_request_clear"] is True
    assert snapshot.values["search_plan"]["primary_title"] == "Data Analyst"
    assert any(e["node"] == "initialize_run" for e in snapshot.values["execution_trace"])


def test_thread_config_rejects_empty_thread_id() -> None:
    with pytest.raises(ValueError):
        build_thread_config("   ")


def test_graph_rejects_invalid_hiring_request() -> None:
    graph = build_graph(llm_client=StubScoutLLMClient())
    config = build_thread_config("run-invalid-001")
    initial_state = create_initial_state(
        run_id="run-invalid-001",
        original_request={"role": "", "location": "Bangalore"},
    )
    with pytest.raises(AppValidationError):
        graph.invoke(initial_state, config=config)


def test_initial_state_isolation_between_runs() -> None:
    """Ensure create_initial_state does not share mutable list references."""
    state_a = create_initial_state("run-a", {"role": "QA", "location": "Pune"})
    state_b = create_initial_state("run-b", {"role": "PM", "location": "Delhi"})
    state_a["warnings"].append("isolated warning")
    assert state_b["warnings"] == []
