"""Batch 6 unit tests for Feature C Glass-Box Execution Trace, sanitization, persistence, and security audit."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from app.services.trace.recorder import TraceRecorder, sanitize_trace_value
from app.storage.database import DatabaseManager

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_o_p_q_real_trace_capture_utc_timestamps_and_state_diff_sanitization() -> None:
    """Tests O, P, Q: TraceRecorder captures real stream chunks, valid UTC timestamps, and strips secrets/private JD."""
    secret_gemini = "AIzaSy-SECRET-KEY-12345"
    secret_groq = "gsk_SECRET_GROQ_67890"
    recorder = TraceRecorder(
        run_id="run_trace_test_01",
        thread_id="run_trace_test_01",
        starting_sequence=1,
        initial_state_snapshot={"run_status": "initialized", "expansion_attempt_count": 0},
        secret_values=[secret_gemini, secret_groq],
    )

    events1 = recorder.record_stream_chunk(
        {
            "broaden_search": {
                "expansion_attempt_count": 1,
                "search_status": "searching",
                "execution_trace": [
                    {
                        "detail": f"Expanded search query (never leak {secret_gemini} or {secret_groq})",
                    }
                ],
            }
        }
    )
    assert len(events1) == 1
    ev = events1[0]
    assert ev.node_name == "broaden_search"
    assert ev.event_type == "search_expansion"
    assert ev.status == "completed"
    assert ev.duration_ms is not None and ev.duration_ms >= 0.0
    # Valid ISO-8601 UTC timestamp
    parsed_dt = datetime.fromisoformat(ev.timestamp_utc)
    assert parsed_dt.tzinfo is not None
    # State diff accurately records before -> after
    assert ev.state_changes["expansion_attempt_count"] == {"before": 0, "after": 1}
    # Secrets redacted
    assert secret_gemini not in ev.summary
    assert secret_groq not in ev.summary
    assert "[REDACTED]" in ev.summary

    # Explicit dict sanitizer strips api_key and existing_jd fields
    sanitized = sanitize_trace_value(
        {
            "groq_api_key": secret_groq,
            "existing_jd": "Confidential internal JD salary details",
            "safe_metric": 42,
        },
        secrets=[secret_groq],
    )
    assert sanitized["groq_api_key"] == "[REDACTED]"
    assert sanitized["existing_jd"] == "[REDACTED]"
    assert sanitized["safe_metric"] == 42


def test_r_and_s_sqlite_trace_persistence_and_duplicate_prevention(tmp_path: Path) -> None:
    """Tests R & S: Trace events persist to SQLite run_trace_events and replay writes never duplicate rows."""
    db = DatabaseManager(tmp_path / "trace_test.db")
    recorder = TraceRecorder(
        run_id="run_persist_01",
        thread_id="run_persist_01",
        starting_sequence=1,
        initial_state_snapshot={"run_status": "initialized"},
    )
    recorder.record_stream_chunk({"initialize_run": {"run_status": "initialized"}})
    recorder.record_stream_chunk({"assess_clarity": {"is_request_clear": True}})
    recorder.record_resumption(
        interruption_type="search_plan_approval",
        summary="User approved search plan.",
    )
    events = recorder.events
    assert len(events) == 3

    # Save twice -> idempotent, zero duplicates
    db.save_trace_events("run_persist_01", events)
    db.save_trace_events("run_persist_01", events)

    loaded = db.get_trace_events("run_persist_01")
    assert len(loaded) == 3
    assert [e.event_id for e in loaded] == [e.event_id for e in events]
    assert [e.sequence for e in loaded] == [1, 2, 3]
    assert loaded[2].event_type == "interrupt_resumed"
    assert loaded[2].duration_ms is None  # Never fabricated for instant boundary markers


def test_al_security_audit_gitignore_env_example_and_no_secrets_in_repo() -> None:
    """Test AL: Verify .gitignore hygiene, empty secrets in .env.example, no .env or Joveo PDF in repo."""
    gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for required_pattern in (".env", ".venv/", "__pycache__/", "*.pyc", "*.db", "*.sqlite3", "*.zip"):
        assert required_pattern in gitignore_text, f"Missing {required_pattern} in .gitignore"

    # No real .env file committed/present in repo
    assert not (REPO_ROOT / ".env").exists()

    # No confidential Joveo assessment PDF inside repo
    pdfs = list(REPO_ROOT.rglob("*.pdf"))
    assert len(pdfs) == 0, f"Unexpected PDF files in repository: {pdfs}"

    # .env.example must keep all secret values empty
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for secret_key in ("GEMINI_API_KEY", "GROQ_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        assert f"{secret_key}=" in env_example
        for line in env_example.splitlines():
            if line.startswith(f"{secret_key}="):
                assert line.strip() == f"{secret_key}=", f"{secret_key} must be empty in .env.example"
