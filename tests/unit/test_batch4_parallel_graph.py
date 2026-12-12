"""Unit tests for Batch 4 batching, genuine LangGraph Send parallel workers, reducers, and aggregation.

Covers Batch 4 Tests A through M, AI, AJ, AQ, AR, AS.
All fixtures are synthetic test postings clearly identified as test data.
"""

from __future__ import annotations

from datetime import datetime, timezone

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, Send

from app.core.config import Settings
from app.graph import build_graph, build_thread_config, create_initial_state
from app.graph.routing import make_dispatch_analysis_batches
from app.graph.state import _merge_batch_results
from app.models.analysis import BatchAnalysisResult
from app.models.postings import JobPosting, SalaryPeriod
from app.services.analysis.aggregation import aggregate_market_analysis
from app.services.analysis.batching import create_analysis_batches
from tests.fixtures.fake_jobs_client import FakeJobsAPIClient, make_adzuna_raw_job
from tests.fixtures.stub_llm import StubScoutLLMClient


def _make_synthetic_postings(count: int) -> list[JobPosting]:
    """Generate ``count`` synthetic JobPosting records for batching and parallel tests."""
    now = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)
    return [
        JobPosting(
            posting_id=f"syn-post-{i:04d}",
            source="synthetic_test",
            source_job_id=f"syn-job-{i:04d}",
            title="Data Analyst",
            company=f"TestCo {i:04d}",
            location="Bangalore",
            description="Requires Python, SQL, Postgres, and NodeJS experience.",
            posted_at=now,
            salary_min=1000000.0,
            salary_max=1400000.0,
            salary_currency="INR",
            salary_period=SalaryPeriod.ANNUAL,
            salary_is_predicted=False,
            original_url=f"https://example.test/jobs/{i}",
        )
        for i in range(1, count + 1)
    ]


# ---------------------------------------------------------------------------
# Batching & LangGraph Send Dispatch (Tests A - F)
# ---------------------------------------------------------------------------


def test_a_b_c_d_e_batch_creation_sizes_200_201_and_500() -> None:
    """Tests A, B, C, D, E: Exact batch-size limits for <=200, 201, and 500 postings."""
    # Test C: <= 200 postings (200 -> 4 batches of 50)
    batches_200 = create_analysis_batches(_make_synthetic_postings(200), batch_size=50, run_id="r200")
    assert len(batches_200) == 4
    assert [info.posting_count for info, _ in batches_200] == [50, 50, 50, 50]
    assert all(len(subset) <= 50 for _, subset in batches_200)

    # Test D: 201 postings -> 5 batches [50, 50, 50, 50, 1]
    batches_201 = create_analysis_batches(_make_synthetic_postings(201), batch_size=50, run_id="r201")
    assert len(batches_201) == 5
    assert [info.posting_count for info, _ in batches_201] == [50, 50, 50, 50, 1]

    # Test E: 500 postings -> 10 batches of 50 with unique batch_ids and complete coverage
    batches_500 = create_analysis_batches(_make_synthetic_postings(500), batch_size=50, run_id="r500")
    assert len(batches_500) == 10
    assert [info.posting_count for info, _ in batches_500] == [50] * 10
    batch_ids = [info.batch_id for info, _ in batches_500]
    assert len(set(batch_ids)) == 10
    all_ids = [pid for info, _ in batches_500 for pid in info.posting_ids]
    assert len(all_ids) == 500
    assert len(set(all_ids)) == 500


def test_f_send_dispatch_emits_genuine_langgraph_send_objects_and_handles_empty() -> None:
    """Test F & M: Router emits genuine langgraph.types.Send objects and skips workers for 0 postings."""
    dispatch = make_dispatch_analysis_batches(batch_size=50)

    # Empty postings -> routes directly to aggregate_analysis without spawning Send workers
    empty_state = create_initial_state(
        run_id="r-empty",
        original_request={"role": "Data Analyst", "location": "Bangalore"},
    )
    assert dispatch(empty_state) == "aggregate_analysis"

    # 125 postings -> emits 3 genuine Send("analyze_skill_batch", ...) objects
    postings_dicts = [p.model_dump(mode="json") for p in _make_synthetic_postings(125)]
    non_empty_state = {
        **empty_state,
        "run_id": "r-125",
        "postings": postings_dicts,
        "search_plan": {"primary_title": "Data Analyst", "location": "Bangalore"},
    }
    sends = dispatch(non_empty_state)
    assert isinstance(sends, list)
    assert len(sends) == 3
    assert all(isinstance(s, Send) for s in sends)
    assert all(s.node == "analyze_skill_batch" for s in sends)
    assert [len(s.arg["postings"]) for s in sends] == [50, 50, 25]


# ---------------------------------------------------------------------------
# Parallel Reducer & Duplicate Batch-Result Protection (Tests I, J)
# ---------------------------------------------------------------------------


def test_i_and_j_parallel_reducer_merges_stably_and_prevents_duplicate_batch_ids() -> None:
    """Tests I & J: _merge_batch_results merges concurrent updates in stable batch_index order
    and deduplicates repeated batch_ids."""
    r2 = {"batch_id": "run-batch-003", "batch_index": 2, "status": "completed", "posting_count": 20}
    r0 = {"batch_id": "run-batch-001", "batch_index": 0, "status": "completed", "posting_count": 50}
    r1 = {"batch_id": "run-batch-002", "batch_index": 1, "status": "completed", "posting_count": 50}
    r1_dup = {"batch_id": "run-batch-002", "batch_index": 1, "status": "completed", "posting_count": 50}

    merged = _merge_batch_results([r2, r0], [r1, r1_dup])
    assert [item["batch_id"] for item in merged] == [
        "run-batch-001",
        "run-batch-002",
        "run-batch-003",
    ]
    assert len(merged) == 3


# ---------------------------------------------------------------------------
# End-to-End Parallel Graph Execution (Tests G, H, K, L, M, AI, AJ, AQ, AR, AS)
# ---------------------------------------------------------------------------


def _run_graph_with_custom_postings(
    *,
    raw_jobs: list[dict],
    llm_client: StubScoutLLMClient,
    settings: Settings,
    thread_id: str,
) -> dict:
    """Execute the full compiled StateGraph through plan approval and Batch 4 Send analysis."""
    jobs_client = FakeJobsAPIClient(
        results_by_query={
            "data analyst": raw_jobs,
            "business data analyst": [],
            "reporting analyst": [],
        },
        default_count_per_query=0,
    )
    graph = build_graph(
        checkpointer=MemorySaver(),
        llm_client=llm_client,
        jobs_client=jobs_client,
        settings=settings,
    )
    config = build_thread_config(thread_id, max_concurrency=settings.analysis_max_concurrency)
    state = create_initial_state(
        run_id=thread_id,
        original_request={"role": "Data Analyst", "location": "Bangalore", "currency": "INR"},
    )
    graph.invoke(state, config=config)
    graph.invoke(Command(resume={"action": "approve"}), config=config)
    return graph.get_state(config).values


def test_g_h_l_ai_aq_as_multiple_parallel_workers_205_postings_and_deterministic_aggregation() -> None:
    """Tests G, H, L, AI, AQ, AS: >200 postings (205 -> 5 Send workers) run in parallel, collect
    all batch results, map evidence IDs, reach 100% skill coverage, and aggregate deterministically."""
    raw_jobs = [
        make_adzuna_raw_job(
            job_id=f"p205-{i:04d}",
            title="Data Analyst",
            company=f"Analytics Co {i:04d}",
            description="Looking for Python, SQL, Postgres, and NodeJS skills.",
            salary_min=1200000.0,
            salary_max=1600000.0,
            salary_is_predicted="0",
        )
        for i in range(1, 206)
    ]
    llm = StubScoutLLMClient()
    settings = Settings(
        _env_file=None,
        min_relevant_postings=50,
        analysis_batch_size=50,
        analysis_max_concurrency=4,
    )

    final_state = _run_graph_with_custom_postings(
        raw_jobs=raw_jobs,
        llm_client=llm,
        settings=settings,
        thread_id="thread-205-parallel",
    )

    assert final_state["total_unique_postings"] == 205
    assert len(final_state["analysis_batches"]) == 5
    assert len(final_state["batch_results"]) == 5
    assert len(final_state["completed_batch_ids"]) == 5
    assert final_state["failed_batch_ids"] == []
    assert llm.skill_extraction_calls == 5
    assert final_state["skill_extraction_coverage"] == 100.0

    # Verify normalized skill aggregation & evidence IDs (Test AQ)
    skills_by_name = {s["skill"]: s for s in final_state["skill_frequencies"]}
    assert skills_by_name["PostgreSQL"]["posting_count"] == 205
    assert skills_by_name["PostgreSQL"]["percentage"] == 100.0
    assert len(skills_by_name["PostgreSQL"]["evidence_ids"]) == 205
    assert skills_by_name["Node.js"]["posting_count"] == 205

    # Test L: Deterministic aggregation produces identical MarketMetrics on repeated calls
    postings_models = [JobPosting.model_validate(p) for p in final_state["postings"]]
    batch_models = [BatchAnalysisResult.model_validate(b) for b in final_state["batch_results"]]
    ref_dt = datetime.fromisoformat(final_state["analysis_reference_date"])
    agg_1 = aggregate_market_analysis(
        postings=postings_models,
        batch_results=batch_models,
        reference_date=ref_dt,
        settings=settings,
    )
    agg_2 = aggregate_market_analysis(
        postings=postings_models,
        batch_results=batch_models,
        reference_date=ref_dt,
        settings=settings,
    )
    assert agg_1.model_dump() == agg_2.model_dump()


def test_aj_invalid_hallucinated_posting_ids_are_rejected() -> None:
    """Test AJ: Hallucinated posting_ids returned by LLM are discarded and never inflate skill counts."""
    raw_jobs = [
        make_adzuna_raw_job(
            job_id=f"valid-{i}",
            title="Data Analyst",
            company=f"Corp {i}",
            description="SQL and Python required.",
        )
        for i in range(1, 16)
    ]
    llm = StubScoutLLMClient(inject_invalid_posting_id=True)
    settings = Settings(_env_file=None, min_relevant_postings=10, analysis_batch_size=50)

    final_state = _run_graph_with_custom_postings(
        raw_jobs=raw_jobs,
        llm_client=llm,
        settings=settings,
        thread_id="thread-invalid-id",
    )

    assert final_state["total_unique_postings"] == 15
    assert "hallucinated_id_999" in final_state["batch_results"][0]["invalid_posting_ids_discarded"]
    skills_by_name = {s["skill"]: s for s in final_state["skill_frequencies"]}
    # Must be 15, NOT 16!
    assert skills_by_name["Python"]["posting_count"] == 15
    assert "hallucinated_id_999" not in skills_by_name["Python"]["evidence_ids"]


def test_k_ar_as_partial_batch_failure_tracks_failed_batch_and_computes_exact_coverage() -> None:
    """Tests K, AR, AS: One failed batch does not crash the run; failed_batch_ids and exact
    skill coverage (50%) are recorded, while deterministic demand metrics still cover 100% of postings."""
    raw_jobs = [
        make_adzuna_raw_job(
            job_id=f"part-{i:03d}",
            title="Data Analyst",
            company=f"Corp {i:03d}",
            description="Python and SQL required.",
        )
        for i in range(1, 101)  # 100 unique postings -> 2 batches of 50
    ]
    thread_id = "thread-partial-fail"
    llm = StubScoutLLMClient(fail_batch_ids={f"{thread_id}-batch-002"})
    settings = Settings(
        _env_file=None,
        min_relevant_postings=50,
        analysis_batch_size=50,
        analysis_batch_max_retries=1,
    )

    final_state = _run_graph_with_custom_postings(
        raw_jobs=raw_jobs,
        llm_client=llm,
        settings=settings,
        thread_id=thread_id,
    )

    assert final_state["total_unique_postings"] == 100
    assert final_state["completed_batch_ids"] == [f"{thread_id}-batch-001"]
    assert final_state["failed_batch_ids"] == [f"{thread_id}-batch-002"]
    assert final_state["skill_extraction_coverage"] == 50.0
    assert final_state["analysis_status"] == "analysis_completed_with_limitations"
    assert final_state["run_status"] == "generated_with_limitations"
    # Deterministic demand still covers all 100 postings!
    assert final_state["demand_metrics"]["total_relevant_postings"] == 100
    # Skills only extracted from the 50 postings in batch 1 (never fabricated for batch 2)
    skills_by_name = {s["skill"]: s for s in final_state["skill_frequencies"]}
    assert skills_by_name["Python"]["posting_count"] == 50
    assert skills_by_name["Python"]["percentage"] == 50.0
    assert any("failed" in lim.lower() for lim in final_state["analysis_limitations"])


def test_m_empty_posting_collection_skips_workers_and_completes_gracefully() -> None:
    """Test M: Zero collected postings skips Send workers and produces honest empty MarketMetrics."""
    llm = StubScoutLLMClient()
    settings = Settings(_env_file=None, min_relevant_postings=15, analysis_batch_size=50)

    final_state = _run_graph_with_custom_postings(
        raw_jobs=[],
        llm_client=llm,
        settings=settings,
        thread_id="thread-empty-analysis",
    )

    assert final_state["total_unique_postings"] == 0
    assert final_state["analysis_batches"] == []
    assert final_state["batch_results"] == []
    assert llm.skill_extraction_calls == 0
    assert final_state["skill_extraction_coverage"] == 0.0
    assert final_state["analysis_status"] == "analysis_completed_with_limitations"
    assert final_state["run_status"] == "generated_with_limitations"
    assert final_state["market_metrics"]["demand"]["total_relevant_postings"] == 0
    assert final_state["market_metrics"]["compensation"]["median_salary"] is None
