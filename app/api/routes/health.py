"""Health check endpoint for verifying backend, SQLite, and LangGraph readiness."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends

from app.api.dependencies import (
    get_app_settings,
    get_compiled_graph,
    get_database_manager,
)
from app.core.config import Settings
from app.core.exceptions import DatabaseError
from app.models.requests import HealthResponse
from app.storage.database import DatabaseManager

logger = logging.getLogger("talent_market_scout.api.health")

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    settings: Settings = Depends(get_app_settings),
    db_manager: DatabaseManager = Depends(get_database_manager),
    graph: Any = Depends(get_compiled_graph),
) -> HealthResponse:
    """Verify application health, database connectivity, and compiled graph state."""
    try:
        db_ok = db_manager.check_connection()
        db_status = "ok" if db_ok else "error"
    except DatabaseError:
        logger.error("Health check detected SQLite connectivity failure.")
        db_status = "error"

    graph_ready = graph is not None
    overall_status = "ok" if (db_status == "ok" and graph_ready) else "degraded"

    return HealthResponse(
        status=overall_status,
        app_name=settings.app_name,
        environment=settings.app_env,
        database_status=db_status,
        graph_compiled=graph_ready,
    )
