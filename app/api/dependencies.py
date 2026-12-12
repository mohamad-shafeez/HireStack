"""Shared FastAPI dependency accessors backed by app.state."""

from __future__ import annotations

from typing import Any

from fastapi import Request
from langgraph.store.base import BaseStore

from app.core.config import Settings
from app.services.runs.manager import RunManager
from app.storage.database import DatabaseManager


def get_app_settings(request: Request) -> Settings:
    """Return active Settings attached to the FastAPI application state."""
    return request.app.state.settings


def get_database_manager(request: Request) -> DatabaseManager:
    """Return active DatabaseManager attached to the FastAPI application state."""
    return request.app.state.db_manager


def get_compiled_graph(request: Request) -> Any:
    """Return compiled LangGraph workflow attached to the FastAPI application state."""
    return request.app.state.graph


def get_preference_store(request: Request) -> BaseStore:
    """Return active LangGraph Store attached to the FastAPI application state."""
    return request.app.state.store


def get_run_manager(request: Request) -> RunManager:
    """Return active RunManager attached to the FastAPI application state."""
    return request.app.state.run_manager
