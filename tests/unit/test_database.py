"""Unit tests for SQLite DatabaseManager foundation."""

from __future__ import annotations

from pathlib import Path

from app.storage.database import DatabaseManager


def test_sqlite_initializes_directory_and_checks_connection(tmp_db_path: Path) -> None:
    assert not tmp_db_path.parent.exists()
    db = DatabaseManager(tmp_db_path)

    assert db.check_connection() is True
    assert tmp_db_path.parent.exists()
    assert tmp_db_path.exists()


def test_sqlite_connection_closes_cleanly_after_context(tmp_db_path: Path) -> None:
    db = DatabaseManager(tmp_db_path)
    with db.get_connection() as conn:
        row = conn.execute("PRAGMA foreign_keys;").fetchone()
        assert row[0] == 1
        captured_conn = conn

    # Attempting to execute on a closed connection should raise sqlite3.ProgrammingError
    import sqlite3
    import pytest

    with pytest.raises(sqlite3.ProgrammingError):
        captured_conn.execute("SELECT 1;")
