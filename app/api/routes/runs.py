"""FastAPI endpoints for HireStack research run lifecycle, HITL resumption, reports, evidence, and Glass-Box trace."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query, Response, status
from fastapi.responses import PlainTextResponse

from app.api.dependencies import get_run_manager
from app.models.analysis import TitleWorkModeSlice
from app.models.clarification import ClarificationAnswerPayload
from app.models.market_brief import JobDescriptionOutput, MarketBrief
from app.models.postings import JobPosting
from app.models.requests import HiringRequest
from app.models.runs import RunStateResponse
from app.models.search import SearchPlanDecisionPayload
from app.models.trace import TraceEvent
from app.services.reporting.json_renderer import render_brief_json
from app.services.runs.manager import RunManager

router = APIRouter(prefix="/api/runs", tags=["runs"])


@router.post(
    "",
    response_model=RunStateResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_run(
    request_body: HiringRequest,
    run_manager: RunManager = Depends(get_run_manager),
) -> RunStateResponse:
    """Create a new research run and advance until the first interrupt or terminal state."""
    return run_manager.start_run(request_body)


@router.get(
    "/{run_id}",
    response_model=RunStateResponse,
)
def get_run_status(
    run_id: str,
    run_manager: RunManager = Depends(get_run_manager),
) -> RunStateResponse:
    """Retrieve the current safe state projection of an existing research run."""
    return run_manager.get_run(run_id)


@router.post(
    "/{run_id}/clarification",
    response_model=RunStateResponse,
)
def submit_clarification_answers(
    run_id: str,
    payload: ClarificationAnswerPayload,
    run_manager: RunManager = Depends(get_run_manager),
) -> RunStateResponse:
    """Resume a paused clarification interrupt on the exact same LangGraph thread."""
    return run_manager.submit_clarification(run_id=run_id, payload=payload)


@router.post(
    "/{run_id}/search-plan",
    response_model=RunStateResponse,
)
def submit_search_plan_decision(
    run_id: str,
    payload: SearchPlanDecisionPayload,
    run_manager: RunManager = Depends(get_run_manager),
) -> RunStateResponse:
    """Resume a paused search-plan approval interrupt (approve, edit+approve, or reject)."""
    return run_manager.submit_search_plan_decision(run_id=run_id, payload=payload)


@router.get(
    "/{run_id}/brief",
    response_model=MarketBrief,
)
def get_run_brief(
    run_id: str,
    run_manager: RunManager = Depends(get_run_manager),
) -> MarketBrief:
    """Return the validated structured JSON MarketBrief for a completed run."""
    return run_manager.get_brief(run_id)


@router.get(
    "/{run_id}/brief/markdown",
    response_class=PlainTextResponse,
)
def get_run_brief_markdown(
    run_id: str,
    run_manager: RunManager = Depends(get_run_manager),
) -> PlainTextResponse:
    """Return the deterministic Markdown market brief for a completed run."""
    markdown_text = run_manager.get_brief_markdown(run_id)
    return PlainTextResponse(
        content=markdown_text,
        media_type="text/markdown; charset=utf-8",
    )


@router.get(
    "/{run_id}/brief/download",
)
def download_run_brief(
    run_id: str,
    format: Literal["json", "markdown"] = Query(default="json"),
    run_manager: RunManager = Depends(get_run_manager),
) -> Response:
    """Download the completed market brief as a JSON or Markdown attachment."""
    if format == "markdown":
        content = run_manager.get_brief_markdown(run_id)
        return Response(
            content=content,
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="hirestack-{run_id}-brief.md"',
            },
        )

    brief = run_manager.get_brief(run_id)
    content = render_brief_json(brief)
    return Response(
        content=content,
        media_type="application/json; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="hirestack-{run_id}-brief.json"',
        },
    )


@router.get(
    "/{run_id}/evidence",
    response_model=list[JobPosting],
)
def get_run_evidence_postings(
    run_id: str,
    posting_ids: str = Query(
        default="",
        description="Comma-separated posting_ids belonging strictly to this run.",
    ),
    run_manager: RunManager = Depends(get_run_manager),
) -> list[JobPosting]:
    """Return exact supporting job postings strictly scoped to ``run_id``."""
    ids = [pid.strip() for pid in posting_ids.split(",") if pid.strip()]
    return run_manager.get_evidence_postings(run_id=run_id, posting_ids=ids)


@router.get(
    "/{run_id}/evidence/{posting_id}",
    response_model=JobPosting,
)
def get_run_evidence_posting(
    run_id: str,
    posting_id: str,
    run_manager: RunManager = Depends(get_run_manager),
) -> JobPosting:
    """Return a single normalized job posting strictly belonging to ``run_id``."""
    return run_manager.get_evidence_posting(run_id=run_id, posting_id=posting_id)


@router.get(
    "/{run_id}/trace",
    response_model=list[TraceEvent],
)
def get_run_trace(
    run_id: str,
    run_manager: RunManager = Depends(get_run_manager),
) -> list[TraceEvent]:
    """Return real, sanitized Glass-Box LangGraph execution trace events for ``run_id``."""
    return run_manager.get_trace(run_id)


@router.get(
    "/{run_id}/market-breakdown",
    response_model=list[TitleWorkModeSlice],
)
def get_run_market_breakdown(
    run_id: str,
    run_manager: RunManager = Depends(get_run_manager),
) -> list[TitleWorkModeSlice]:
    """Return Feature A Title-Variant & Work-Mode Breakdown slices for ``run_id``."""
    return run_manager.get_market_breakdown(run_id)


@router.get(
    "/{run_id}/job-description",
    response_model=JobDescriptionOutput,
)
def get_run_job_description(
    run_id: str,
    run_manager: RunManager = Depends(get_run_manager),
) -> JobDescriptionOutput:
    """Return Feature B Client-Ready Job Ad Lead or Existing JD Market-Gap Audit."""
    return run_manager.get_job_description(run_id)
