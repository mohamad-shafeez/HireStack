"""Application exception hierarchy and FastAPI error handlers."""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger("talent_market_scout.exceptions")


class TalentScoutError(Exception):
    """Base application exception with safe, structured client metadata."""

    error_code: str = "INTERNAL_ERROR"
    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR

    def __init__(
        self,
        message: str,
        *,
        error_code: Optional[str] = None,
        status_code: Optional[int] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}


class ConfigurationError(TalentScoutError):
    """Raised when required configuration (such as LLM credentials) is missing or invalid."""

    error_code = "CONFIGURATION_ERROR"
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE


class AppValidationError(TalentScoutError):
    """Raised when domain or request validation fails."""

    error_code = "VALIDATION_ERROR"
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT


class RunNotFoundError(TalentScoutError):
    """Raised when a requested run_id does not exist."""

    error_code = "RUN_NOT_FOUND"
    status_code = status.HTTP_404_NOT_FOUND


class RunStateConflictError(TalentScoutError):
    """Raised when resuming a run that is not paused or paused on a different step."""

    error_code = "RUN_STATE_CONFLICT"
    status_code = status.HTTP_409_CONFLICT


class JobsAPIError(TalentScoutError):
    """Raised when an external jobs API call fails (Batch 3+)."""

    error_code = "JOBS_API_ERROR"
    status_code = status.HTTP_502_BAD_GATEWAY


class JobsAPIRateLimitError(JobsAPIError):
    """Raised when the external jobs API enforces rate limits (Batch 3+)."""

    error_code = "JOBS_API_RATE_LIMIT"
    status_code = status.HTTP_429_TOO_MANY_REQUESTS


class LLMServiceError(TalentScoutError):
    """Raised when an LLM call fails or returns unusable output (Batch 2+)."""

    error_code = "LLM_SERVICE_ERROR"
    status_code = status.HTTP_502_BAD_GATEWAY


class WorkflowError(TalentScoutError):
    """Raised when LangGraph execution or resumption encounters an invalid state."""

    error_code = "WORKFLOW_ERROR"
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR


class DatabaseError(TalentScoutError):
    """Raised when SQLite operations fail."""

    error_code = "DATABASE_ERROR"
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR


def register_exception_handlers(app: FastAPI) -> None:
    """Attach safe, consistent JSON exception handlers to a FastAPI app."""

    @app.exception_handler(TalentScoutError)
    async def handle_talent_scout_error(
        request: Request, exc: TalentScoutError
    ) -> JSONResponse:
        logger.warning(
            "Application error on %s %s [%s]: %s",
            request.method,
            request.url.path,
            exc.error_code,
            exc.message,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error_code": exc.error_code,
                "message": exc.message,
                "details": exc.details,
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        logger.warning(
            "Request validation failed on %s %s (%d issues)",
            request.method,
            request.url.path,
            len(exc.errors()),
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "error_code": "REQUEST_VALIDATION_ERROR",
                "message": "Invalid request payload.",
                "details": {"errors": exc.errors()},
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        request: Request, exc: Exception
    ) -> JSONResponse:
        # Log full traceback server-side, never expose internal stack traces to clients.
        logger.exception(
            "Unhandled exception on %s %s",
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error_code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected internal error occurred.",
                "details": {},
            },
        )
