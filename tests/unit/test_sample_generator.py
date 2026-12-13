"""Offline unit tests for scripts/generate_samples.py (US2)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import SecretStr

import scripts.generate_samples as gen_samples
from app.core.config import Settings
from tests.fixtures.fake_jobs_client import FakeJobsAPIClient
from tests.fixtures.stub_llm import StubScoutLLMClient


def test_sample_generator_imports_build_graph_and_validates_credentials() -> None:
    """T013/T014: Uses build_graph and supports Gemini-only, Groq-only, and dual configs."""
    assert callable(gen_samples.build_graph)

    # Gemini-only passes
    gen_samples._require_live_credentials(
        Settings(
            _env_file=None,
            llm_provider="google",
            llm_model="gemini-2.5-flash",
            gemini_api_key=SecretStr("gem-key"),
            adzuna_app_id=SecretStr("adz-id"),
            adzuna_app_key=SecretStr("adz-key"),
        )
    )

    # Groq-only passes (GEMINI_API_KEY omitted)
    gen_samples._require_live_credentials(
        Settings(
            _env_file=None,
            llm_provider="groq",
            llm_model="llama-3.3-70b-versatile",
            groq_api_key=SecretStr("groq-key"),
            adzuna_app_id=SecretStr("adz-id"),
            adzuna_app_key=SecretStr("adz-key"),
        )
    )

    # Dual Gemini + Groq fallback passes
    gen_samples._require_live_credentials(
        Settings(
            _env_file=None,
            llm_provider="google",
            llm_model="gemini-2.5-flash",
            gemini_api_key=SecretStr("gem-key"),
            llm_fallback_provider="groq",
            llm_fallback_model="llama-3.3-70b-versatile",
            groq_api_key=SecretStr("groq-key"),
            adzuna_app_id=SecretStr("adz-id"),
            adzuna_app_key=SecretStr("adz-key"),
        )
    )

    # Missing keys raise SystemExit clearly
    with pytest.raises(SystemExit) as exc_missing:
        gen_samples._require_live_credentials(Settings(_env_file=None))
    msg = str(exc_missing.value)
    assert "LLM_MODEL" in msg
    assert "GEMINI_API_KEY" in msg
    assert "ADZUNA_APP_ID" in msg
    assert "ADZUNA_APP_KEY" in msg

    # Partial fallback configuration fails cleanly
    with pytest.raises(SystemExit) as exc_fb:
        gen_samples._require_live_credentials(
            Settings(
                _env_file=None,
                llm_provider="google",
                llm_model="gemini-2.5-flash",
                gemini_api_key=SecretStr("gem-key"),
                llm_fallback_provider="groq",
                adzuna_app_id=SecretStr("adz-id"),
                adzuna_app_key=SecretStr("adz-key"),
            )
        )
    assert "GROQ_API_KEY" in str(exc_fb.value)
    assert "LLM_FALLBACK_MODEL" in str(exc_fb.value)


def test_build_clarification_answers_maps_by_question_topic() -> None:
    """Clarification answer helper maps role, location, and seniority regardless of order."""
    questions = [
        "Should the search target all of Texas or a specific city or metro area?",
        "What seniority or years of experience level are you hiring for?",
        "Which type of engineering discipline is this role?",
    ]
    answers = gen_samples._build_clarification_answers(questions)
    assert len(answers) == 3
    assert "Austin, Texas" in answers[0]
    assert "3-5 years" in answers[1]
    assert "Backend Software Engineer" in answers[2]


def test_generate_sample_runs_initializes_sqlite_and_writes_both_workflows(tmp_path: Path) -> None:
    """Runs both clear and ambiguous flows via injected test stubs into tmp_path only."""
    db_path = tmp_path / "data" / "samples_test.db"
    samples_root = tmp_path / "samples"
    settings = Settings(
        _env_file=None,
        database_path=str(db_path),
        min_relevant_postings=5,
    )

    clear_dir, ambig_dir = gen_samples.generate_sample_runs(
        settings=settings,
        samples_root=samples_root,
        llm_client=StubScoutLLMClient(),
        jobs_client=FakeJobsAPIClient(default_count_per_query=6),
    )

    # SQLite directory and all four tables initialized
    assert db_path.exists()
    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        }
    assert {"run_postings", "run_search_attempts", "run_reports", "run_trace_events"}.issubset(tables)

    required_files = {
        "run_input.json",
        "questions_and_answers.json",
        "brief.json",
        "brief.md",
        "run_notes.json",
    }
    assert required_files.issubset({p.name for p in clear_dir.iterdir()})
    assert required_files.issubset({p.name for p in ambig_dir.iterdir()})

    clear_qa = json.loads((clear_dir / "questions_and_answers.json").read_text(encoding="utf-8"))
    ambig_qa = json.loads((ambig_dir / "questions_and_answers.json").read_text(encoding="utf-8"))
    assert clear_qa["clarification_skipped"] is True
    assert ambig_qa["clarification_skipped"] is False
    assert len(ambig_qa["questions"]) >= 1
    assert len(ambig_qa["answers"]) == len(ambig_qa["questions"])
