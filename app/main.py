"""FastAPI application factory and default ASGI entrypoint for HireStack."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.store.base import BaseStore

from app.api.routes import health_router, runs_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import setup_logging
from app.graph.builder import build_graph
from app.services.job_search.adzuna_client import JobsAPIClient
from app.services.llm.factory import ScoutLLMClient
from app.services.memory.store import create_preference_store
from app.services.runs.manager import RunManager
from app.storage.database import DatabaseManager

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def create_app(
    settings: Optional[Settings] = None,
    llm_client: Optional[ScoutLLMClient] = None,
    jobs_client: Optional[JobsAPIClient] = None,
    store: Optional[BaseStore] = None,
) -> FastAPI:
    """Create and configure the HireStack FastAPI application instance.

    Accepting optional ``settings``, ``llm_client``, ``jobs_client``, and ``store``
    enables deterministic integration testing with temporary SQLite paths, stubbed
    LLMs, offline fake jobs clients, and isolated LangGraph preference stores.
    """
    active_settings = settings or get_settings()
    setup_logging(
        log_level=active_settings.log_level,
        secrets=active_settings.configured_secret_values(),
    )
    logger = logging.getLogger("talent_market_scout.main")

    application = FastAPI(
        title=active_settings.app_name,
        version="0.5.0",
        description=active_settings.app_tagline,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(application)

    # Attach core singletons to app.state
    db_manager = DatabaseManager(active_settings.database_path)
    db_manager.initialize_directory()
    preference_store = store if store is not None else create_preference_store()
    compiled_graph = build_graph(
        llm_client=llm_client,
        settings=active_settings,
        jobs_client=jobs_client,
        db_manager=db_manager,
        store=preference_store,
    )
    run_manager = RunManager(
        graph=compiled_graph,
        settings=active_settings,
        db_manager=db_manager,
    )

    application.state.settings = active_settings
    application.state.db_manager = db_manager
    application.state.store = preference_store
    application.state.graph = compiled_graph
    application.state.run_manager = run_manager

    # Mount API routes
    application.include_router(health_router)
    application.include_router(runs_router)

    # Mount standalone HTML/CSS/JS frontend (zero inline styles or scripts)
    if FRONTEND_DIR.exists():
        application.mount(
            "/static",
            StaticFiles(directory=str(FRONTEND_DIR)),
            name="static",
        )

        @application.get("/", include_in_schema=False)
        def serve_frontend() -> FileResponse:
            return FileResponse(FRONTEND_DIR / "index.html")

    logger.info("Application initialized: %s", active_settings.get_safe_summary())
    return application


app = create_app()
