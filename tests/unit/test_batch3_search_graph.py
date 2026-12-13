"""Unit tests for Batch 3 LangChain @tool, model-directed ToolNode loop, and bounded expansion.

Covers Batch 3 Tests N, O, P, Q, R, Y, Z, AA, AB, AC, AD, AE, AF, AG, AH
(and serves as Batch 4 regression test BC).
"""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.core.config import Settings
from app.core.exceptions import JobsAPIError
from app.graph import build_graph, build_thread_config, create_initial_state
from app.storage.database import DatabaseManager
from app.tools.job_search_tool import create_search_jobs_tool
from tests.fixtures.fake_jobs_client import FakeJobsAPIClient, make_adzuna_raw_job
from tests.fixtures.stub_llm import StubScoutLLMClient


def _run_through_plan_approval(
    *,
    llm_client: StubScoutLLMClient,
    jobs_client: FakeJobsAPIClient,
    settings: Settings,
    db_manager: DatabaseManager | None = None,
    thread_id: str = "thread-b3",
) -> dict:
    """Helper: start a clear request, approve the search plan, and return final graph state."""
    graph = build_graph(
        checkpointer=MemorySaver(),
        llm_client=llm_client,
        jobs_client=jobs_client,
        settings=settings,
        db_manager=db_manager,
    )
    config = build_thread_config(thread_id)
    state = create_initial_state(
        run_id=thread_id,
        original_request={"role": "Data Analyst", "location": "Bangalore"},
    )
    graph.invoke(state, config=config)
    graph.invoke(Command(resume={"action": "approve"}), config=config)
    return graph.get_state(config).values


def test_n_langchain_tool_registration_and_schema() -> None:
    """Test N: search_jobs is a genuine LangChain @tool (BaseTool) with validated schema."""
    fake_client = FakeJobsAPIClient(default_count_per_query=2)
    tool = create_search_jobs_tool(fake_client)

    assert isinstance(tool, BaseTool)
    assert tool.name == "search_jobs"
    assert "Adzuna" in tool.description

    raw_output = tool.invoke(
        {
            "query": "Data Analyst",
            "location": "Bangalore",
            "date_range_days": 30,
            "max_results": 20,
        }
    )
    parsed = json.loads(raw_output)
    assert parsed["status"] == "succeeded"
    assert parsed["query"] == "Data Analyst"
    assert len(parsed["postings"]) == 2
    assert len(fake_client.calls) == 1

    # Generated tool schema exposes zero nullable/anyOf fields and does not expose country to LLM
    json_schema = tool.args_schema.model_json_schema()
    openai_schema = convert_to_openai_tool(tool)
    params = openai_schema["function"]["parameters"]
    assert "country" not in json_schema["properties"]
    assert "country" not in params["properties"]
    assert params["required"] == ["query", "location"]
    for prop_name, prop_schema in params["properties"].items():
        assert "anyOf" not in prop_schema, f"Unexpected nullable anyOf in {prop_name}: {prop_schema}"
        assert prop_schema.get("type") in {"string", "integer"}

    # Trusted default_country and explicit_country override resolve deterministically in Python
    tool_gb = create_search_jobs_tool(fake_client, default_country="gb")
    out_gb = json.loads(tool_gb.invoke({"query": "Data Analyst", "location": "Unknown City"}))
    assert out_gb["country"] == "gb"
    assert fake_client.calls[-1]["country"] == "gb"

    tool_override = create_search_jobs_tool(fake_client, explicit_country="India")
    out_override = json.loads(tool_override.invoke({"query": "Data Analyst", "location": "Austin, Texas"}))
    assert out_override["country"] == "in"
    assert fake_client.calls[-1]["country"] == "in"

    tool_bad = create_search_jobs_tool(fake_client, explicit_country="Atlantis")
    out_bad = json.loads(tool_bad.invoke({"query": "Data Analyst", "location": "Bangalore"}))
    assert out_bad["status"] == "failed"
    assert "Unsupported Adzuna country" in (out_bad["error_message"] or "")


def test_search_agent_compacts_tool_messages_for_llm_while_preserving_state_postings() -> None:
    """_compact_search_messages_for_llm strips bulky postings lists without mutating state ToolMessages."""
    from langchain_core.messages import HumanMessage, ToolMessage

    from app.graph.nodes.search_node import _compact_search_messages_for_llm

    full_payload = {
        "status": "succeeded",
        "query": "Data Analyst",
        "location": "Bangalore",
        "country": "in",
        "raw_count": 50,
        "postings": [{"posting_id": f"p-{i}", "description": "x" * 500} for i in range(50)],
    }
    orig_msg = ToolMessage(content=json.dumps(full_payload), tool_call_id="call_1", name="search_jobs")
    compacted = _compact_search_messages_for_llm([HumanMessage(content="hi"), orig_msg])

    assert len(compacted) == 2
    compact_payload = json.loads(compacted[1].content)
    assert "postings" not in compact_payload
    assert compact_payload["postings_returned_count"] == 50
    assert len(json.loads(orig_msg.content)["postings"]) == 50


def test_o_p_q_r_y_model_bound_tool_loop_multiple_titles_tracking_and_coverage_sufficient() -> None:
    """Tests O, P, Q, R, Y: Model binds search_jobs, executes via ToolNode for multiple titles,
    tracks queries, and completes without expansion when threshold is met."""
    llm = StubScoutLLMClient()
    jobs = FakeJobsAPIClient(default_count_per_query=8)
    settings = Settings(_env_file=None, min_relevant_postings=20)

    final_state = _run_through_plan_approval(
        llm_client=llm,
        jobs_client=jobs,
        settings=settings,
        thread_id="thread-sufficient",
    )

    assert "search_jobs" in llm.bound_tool_names
    assert llm.search_agent_calls == 2
    assert len(final_state["executed_search_queries"]) == 3
    assert "Data Analyst" in final_state["executed_search_queries"]
    assert "Business Data Analyst" in final_state["executed_search_queries"]
    assert "Reporting Analyst" in final_state["executed_search_queries"]
    assert final_state["coverage_decision"] == "sufficient"
    assert final_state["expansion_attempt_count"] == 0
    assert final_state["search_status"] == "search_completed"
    assert final_state["analysis_status"] in {"analysis_completed", "analysis_completed_with_limitations"}
    assert final_state["run_status"] in {"generated", "generated_with_limitations"}
    assert final_state["total_unique_postings"] == 24
    assert len(final_state["postings"]) == 24


def test_z_first_search_expansion_succeeds_and_stops() -> None:
    """Test Z: Insufficient initial results trigger Expansion 1 and stop once threshold is met."""
    llm = StubScoutLLMClient()
    results_map = {
        "data analyst": [
            make_adzuna_raw_job(job_id=f"init-da-{i}", title="Data Analyst", company=f"DA Corp {i}")
            for i in range(3)
        ],
        "business data analyst": [
            make_adzuna_raw_job(job_id=f"init-bda-{i}", title="Business Data Analyst", company=f"BDA Corp {i}")
            for i in range(3)
        ],
        "reporting analyst": [
            make_adzuna_raw_job(job_id=f"init-ra-{i}", title="Reporting Analyst", company=f"RA Corp {i}")
            for i in range(3)
        ],
        "bi data analyst": [
            make_adzuna_raw_job(job_id=f"exp1-bi-{i}", title="BI Data Analyst", company=f"BI Corp {i}")
            for i in range(4)
        ],
        "analytics data analyst": [
            make_adzuna_raw_job(job_id=f"exp1-an-{i}", title="Analytics Data Analyst", company=f"AN Corp {i}")
            for i in range(4)
        ],
    }
    jobs = FakeJobsAPIClient(results_by_query=results_map)
    settings = Settings(_env_file=None, min_relevant_postings=15)

    final_state = _run_through_plan_approval(
        llm_client=llm,
        jobs_client=jobs,
        settings=settings,
        thread_id="thread-exp-1",
    )

    assert final_state["expansion_attempt_count"] == 1
    assert llm.expansion_calls == 1
    assert final_state["coverage_decision"] == "sufficient"
    assert final_state["search_status"] == "search_completed"
    assert final_state["analysis_status"] in {"analysis_completed", "analysis_completed_with_limitations"}
    assert final_state["run_status"] in {"generated", "generated_with_limitations"}
    assert final_state["total_unique_postings"] == 17


def test_aa_ab_af_second_expansion_and_proof_third_expansion_cannot_occur() -> None:
    """Tests AA, AB, AF: Runs Expansion 1 and Expansion 2, proves a 3rd expansion is impossible,
    and completes honestly with limitations when postings remain below threshold."""
    llm = StubScoutLLMClient()
    jobs = FakeJobsAPIClient(default_count_per_query=2)
    settings = Settings(_env_file=None, min_relevant_postings=30)

    final_state = _run_through_plan_approval(
        llm_client=llm,
        jobs_client=jobs,
        settings=settings,
        thread_id="thread-exp-2-cap",
    )

    assert final_state["expansion_attempt_count"] == 2
    assert llm.expansion_calls == 2
    assert final_state["expansion_attempt_count"] <= 2
    assert final_state["coverage_decision"] == "exhausted"
    assert final_state["search_status"] == "search_completed_with_limitations"
    assert final_state["analysis_status"] == "analysis_completed_with_limitations"
    assert final_state["run_status"] == "generated_with_limitations"
    assert final_state["total_unique_postings"] == 14
    assert any("2 expansion attempt(s)" in lim for lim in final_state["search_limitations"])


def test_ac_and_ad_http_retries_and_pagination_do_not_consume_expansion_attempts() -> None:
    """Tests AC & AD: Multiple pages and HTTP retries inside Adzuna queries keep expansion_attempt_count == 0."""
    llm = StubScoutLLMClient()
    jobs = FakeJobsAPIClient(
        default_count_per_query=7,
        pages_fetched_per_query=3,
        http_retries_per_query=2,
    )
    settings = Settings(_env_file=None, min_relevant_postings=20)

    final_state = _run_through_plan_approval(
        llm_client=llm,
        jobs_client=jobs,
        settings=settings,
        thread_id="thread-retry-page-sep",
    )

    assert final_state["expansion_attempt_count"] == 0
    assert final_state["search_status"] == "search_completed"
    assert final_state["analysis_status"] in {"analysis_completed", "analysis_completed_with_limitations"}
    assert final_state["run_status"] in {"generated", "generated_with_limitations"}
    assert all(a["pages_fetched"] == 3 for a in final_state["search_attempts"])
    assert all(a["http_retries_used"] == 2 for a in final_state["search_attempts"])


def test_ae_previously_executed_queries_are_not_repeated_unnecessarily() -> None:
    """Test AE: Duplicate queries suggested by expansion or agent are filtered and never re-fetched."""
    llm = StubScoutLLMClient(
        expansion_queries_by_round={
            1: ["Data Analyst", "Reporting Analyst"],
        }
    )
    jobs = FakeJobsAPIClient(default_count_per_query=2)
    settings = Settings(_env_file=None, min_relevant_postings=30)

    final_state = _run_through_plan_approval(
        llm_client=llm,
        jobs_client=jobs,
        settings=settings,
        thread_id="thread-no-dup-queries",
    )

    called_queries = [c["query"].lower() for c in jobs.calls]
    assert len(called_queries) == len(set(called_queries)), "Duplicate query was executed!"
    assert final_state["search_status"] == "search_completed_with_limitations"
    assert final_state["analysis_status"] == "analysis_completed_with_limitations"
    assert final_state["run_status"] == "generated_with_limitations"
    assert any("additional non-duplicate" in lim.lower() for lim in final_state["search_limitations"])


def test_ag_zero_result_search_discloses_limitations_without_fabricating_postings() -> None:
    """Test AG: Zero results across all passes completes honestly with 0 postings and clear disclosure."""
    llm = StubScoutLLMClient()
    jobs = FakeJobsAPIClient(default_count_per_query=0)
    settings = Settings(_env_file=None, min_relevant_postings=15)

    final_state = _run_through_plan_approval(
        llm_client=llm,
        jobs_client=jobs,
        settings=settings,
        thread_id="thread-zero-results",
    )

    assert final_state["total_unique_postings"] == 0
    assert final_state["postings"] == []
    assert final_state["search_status"] == "search_completed_with_limitations"
    assert final_state["analysis_status"] == "analysis_completed_with_limitations"
    assert final_state["run_status"] == "generated_with_limitations"
    assert final_state["expansion_attempt_count"] == 2
    assert llm.skill_extraction_calls == 0
    assert any("collected 0 relevant unique posting(s)" in lim.lower() for lim in final_state["search_limitations"])


def test_ah_api_failure_reports_search_failed_without_fabricating_postings(tmp_path: Path) -> None:
    """Test AH: API error leaves zero fabricated postings, records api_error_details, and sets search_failed."""
    db = DatabaseManager(tmp_path / "api_fail.db")
    db.ensure_search_tables()

    llm = StubScoutLLMClient()
    jobs = FakeJobsAPIClient(
        raise_error=JobsAPIError("Adzuna authentication failed (HTTP 401).", details={"status_code": 401})
    )
    settings = Settings(_env_file=None, min_relevant_postings=15)

    final_state = _run_through_plan_approval(
        llm_client=llm,
        jobs_client=jobs,
        settings=settings,
        db_manager=db,
        thread_id="thread-api-fail",
    )

    assert final_state["run_status"] == "search_failed"
    assert final_state["search_status"] == "search_failed"
    assert final_state["total_unique_postings"] == 0
    assert final_state["postings"] == []
    assert final_state["api_error_details"]
    assert any("401" in err for err in final_state["api_error_details"])
    assert llm.skill_extraction_calls == 0
    assert db.get_run_postings("thread-api-fail") == []
