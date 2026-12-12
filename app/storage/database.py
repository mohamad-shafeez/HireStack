"""Centralized SQLite connection helper and idempotent Batch 3/5/6 persistence."""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from app.core.exceptions import DatabaseError
from app.models.market_brief import MarketBrief
from app.models.postings import JobPosting
from app.models.search import SearchAttempt
from app.models.trace import TraceEvent

logger = logging.getLogger("talent_market_scout.storage.database")


class DatabaseManager:
    """Manages SQLite database path initialization, safe connections, and run persistence.

    Stores:
    - Normalized job postings (`run_postings`) and search audit attempts (`run_search_attempts`)
    - Final validated MarketBrief JSON & Markdown reports (`run_reports`)
    - Glass-Box LangGraph execution trace events (`run_trace_events`)
    All writes are idempotent per `run_id`. Never stores API keys, secrets, or LangGraph
    checkpoint state (which lives in MemorySaver) or long-term preferences (which live in
    LangGraph Store).
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)

    @property
    def db_path(self) -> Path:
        return self._db_path

    def initialize_directory(self) -> None:
        """Ensure the parent directory for the SQLite file exists."""
        try:
            parent = self._db_path.parent
            if parent and str(parent) != ".":
                parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.error("Failed to initialize database directory '%s'.", self._db_path.parent)
            raise DatabaseError(
                "Could not initialize database directory.",
                details={"path": str(self._db_path.parent)},
            ) from exc

    @contextmanager
    def get_connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection and guarantee clean close/rollback."""
        self.initialize_directory()
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(self._db_path))
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            if conn is not None:
                conn.rollback()
            logger.error("SQLite operation failed on '%s': %s", self._db_path, exc)
            raise DatabaseError("A database operation failed.") from exc
        finally:
            if conn is not None:
                conn.close()

    def check_connection(self) -> bool:
        """Verify that SQLite can open the database file and execute a simple query."""
        with self.get_connection() as conn:
            cursor = conn.execute("SELECT 1;")
            row = cursor.fetchone()
            return row is not None and row[0] == 1

    def ensure_search_tables(self) -> None:
        """Create minimal Batch 3 tables for normalized postings and search attempts."""
        with self.get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_postings (
                    run_id TEXT NOT NULL,
                    posting_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    source_job_id TEXT,
                    title TEXT NOT NULL,
                    company TEXT,
                    location TEXT,
                    original_url TEXT,
                    payload_json TEXT NOT NULL,
                    saved_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, posting_id)
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_search_attempts (
                    run_id TEXT NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    expansion_round INTEGER NOT NULL,
                    query TEXT NOT NULL,
                    location TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    saved_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, attempt_number)
                );
                """
            )

    def ensure_report_tables(self) -> None:
        """Create Batch 5 table for idempotent MarketBrief JSON & Markdown report storage."""
        with self.get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_reports (
                    run_id TEXT PRIMARY KEY,
                    report_status TEXT NOT NULL,
                    generation_mechanism TEXT NOT NULL,
                    brief_json TEXT NOT NULL,
                    markdown_text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def ensure_trace_tables(self) -> None:
        """Create Batch 6 table for idempotent Glass-Box LangGraph trace events."""
        with self.get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_trace_events (
                    run_id TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    node_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, event_id)
                );
                """
            )

    def save_run_postings(self, run_id: str, postings: list[JobPosting]) -> int:
        """Idempotently persist deduplicated postings for a run (replaces stale run snapshot)."""
        self.ensure_search_tables()
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            conn.execute("DELETE FROM run_postings WHERE run_id = ?;", (run_id,))
            rows = [
                (
                    run_id,
                    p.posting_id,
                    p.source,
                    p.source_job_id,
                    p.title,
                    p.company,
                    p.location,
                    p.original_url,
                    json.dumps(p.model_dump(mode="json")),
                    now,
                )
                for p in postings
            ]
            if rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO run_postings (
                        run_id, posting_id, source, source_job_id, title,
                        company, location, original_url, payload_json, saved_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    rows,
                )
        return len(rows)

    def get_run_postings(self, run_id: str) -> list[JobPosting]:
        """Load persisted normalized JobPostings for a run_id."""
        self.ensure_search_tables()
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT payload_json FROM run_postings WHERE run_id = ? ORDER BY posting_id;",
                (run_id,),
            )
            return [JobPosting.model_validate(json.loads(row["payload_json"])) for row in cursor.fetchall()]

    def get_run_posting_by_id(self, run_id: str, posting_id: str) -> Optional[JobPosting]:
        """Retrieve a single posting belonging strictly to ``run_id``."""
        self.ensure_search_tables()
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT payload_json FROM run_postings WHERE run_id = ? AND posting_id = ?;",
                (run_id, posting_id),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            return JobPosting.model_validate(json.loads(row["payload_json"]))

    def get_run_postings_by_ids(self, run_id: str, posting_ids: list[str]) -> list[JobPosting]:
        """Retrieve multiple postings strictly belonging to ``run_id``, preserving requested order."""
        clean_ids = [pid.strip() for pid in posting_ids if pid and pid.strip()]
        if not clean_ids:
            return []
        self.ensure_search_tables()
        placeholders = ",".join("?" for _ in clean_ids)
        with self.get_connection() as conn:
            cursor = conn.execute(
                f"SELECT posting_id, payload_json FROM run_postings "
                f"WHERE run_id = ? AND posting_id IN ({placeholders});",
                [run_id, *clean_ids],
            )
            by_id = {
                row["posting_id"]: JobPosting.model_validate(json.loads(row["payload_json"]))
                for row in cursor.fetchall()
            }
        ordered: list[JobPosting] = []
        seen: set[str] = set()
        for pid in clean_ids:
            if pid in by_id and pid not in seen:
                ordered.append(by_id[pid])
                seen.add(pid)
        return ordered

    def save_search_attempts(self, run_id: str, attempts: list[SearchAttempt]) -> int:
        """Idempotently persist search audit attempts for a run_id."""
        self.ensure_search_tables()
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            rows = [
                (
                    run_id,
                    attempt.attempt_number,
                    attempt.expansion_round,
                    attempt.query,
                    attempt.location,
                    attempt.status,
                    json.dumps(attempt.model_dump(mode="json")),
                    now,
                )
                for attempt in attempts
            ]
            if rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO run_search_attempts (
                        run_id, attempt_number, expansion_round, query,
                        location, status, payload_json, saved_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    rows,
                )
        return len(rows)

    def get_search_attempts(self, run_id: str) -> list[SearchAttempt]:
        """Load persisted SearchAttempt audit records for a run_id."""
        self.ensure_search_tables()
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT payload_json FROM run_search_attempts WHERE run_id = ? ORDER BY attempt_number;",
                (run_id,),
            )
            return [SearchAttempt.model_validate(json.loads(row["payload_json"])) for row in cursor.fetchall()]

    def save_run_report(
        self,
        *,
        run_id: str,
        brief: MarketBrief,
        markdown_text: str,
    ) -> dict[str, Any]:
        """Idempotently persist final MarketBrief JSON and Markdown for a run_id."""
        self.ensure_report_tables()
        now = datetime.now(timezone.utc).isoformat()
        brief_json = brief.model_dump_json(indent=2)
        with self.get_connection() as conn:
            existing = conn.execute(
                "SELECT created_at FROM run_reports WHERE run_id = ?;",
                (run_id,),
            ).fetchone()
            created_at = existing["created_at"] if existing is not None else now
            conn.execute(
                """
                INSERT OR REPLACE INTO run_reports (
                    run_id, report_status, generation_mechanism,
                    brief_json, markdown_text, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run_id,
                    brief.report_status,
                    brief.generation_mechanism,
                    brief_json,
                    markdown_text,
                    created_at,
                    now,
                ),
            )
        return {
            "run_id": run_id,
            "report_status": brief.report_status,
            "generation_mechanism": brief.generation_mechanism,
            "created_at": created_at,
            "updated_at": now,
        }

    def get_run_report(self, run_id: str) -> Optional[dict[str, Any]]:
        """Load persisted MarketBrief and Markdown report for ``run_id``."""
        self.ensure_report_tables()
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT run_id, report_status, generation_mechanism,
                       brief_json, markdown_text, created_at, updated_at
                FROM run_reports WHERE run_id = ?;
                """,
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "run_id": row["run_id"],
                "report_status": row["report_status"],
                "generation_mechanism": row["generation_mechanism"],
                "brief": MarketBrief.model_validate_json(row["brief_json"]),
                "markdown": row["markdown_text"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }

    def save_trace_events(self, run_id: str, events: list[TraceEvent]) -> int:
        """Idempotently persist Glass-Box TraceEvents for ``run_id`` (prevents duplicates on replay)."""
        if not events:
            return 0
        self.ensure_trace_tables()
        rows = [
            (
                run_id,
                ev.event_id,
                ev.sequence,
                ev.event_type,
                ev.node_name,
                ev.status,
                ev.timestamp_utc,
                ev.model_dump_json(),
            )
            for ev in events
        ]
        with self.get_connection() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO run_trace_events (
                    run_id, event_id, sequence, event_type,
                    node_name, status, timestamp_utc, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                rows,
            )
        return len(rows)

    def get_trace_events(self, run_id: str) -> list[TraceEvent]:
        """Load persisted Glass-Box TraceEvents for ``run_id`` in chronological sequence order."""
        self.ensure_trace_tables()
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT payload_json FROM run_trace_events WHERE run_id = ? ORDER BY sequence ASC, event_id ASC;",
                (run_id,),
            )
            return [TraceEvent.model_validate_json(row["payload_json"]) for row in cursor.fetchall()]
