"""Generate the two required live Joveo sample runs using real Adzuna and Gemini/Groq APIs.

Refuses to run with synthetic stubs or missing credentials so sample artifacts
always reflect genuine live job postings.

Usage:
    python3 scripts/generate_samples.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Ensure repository root is importable when invoked directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import Settings
from app.graph.builder import build_graph
from app.models.clarification import ClarificationAnswerPayload
from app.models.requests import HiringRequest
from app.models.search import SearchPlanDecisionPayload
from app.services.job_search.adzuna_client import AdzunaClient, JobsAPIClient
from app.services.llm.factory import ScoutLLMClient, create_llm_client, normalize_provider_name
from app.services.memory.store import create_preference_store
from app.services.runs.manager import RunManager
from app.storage.database import DatabaseManager


def _require_live_credentials(settings: Settings) -> None:
    """Validate that live LLM (Gemini or Groq) and Adzuna credentials exist before running."""
    missing: list[str] = []

    try:
        primary_provider = normalize_provider_name(settings.llm_provider, default="google")
    except Exception:
        primary_provider = "google"

    if primary_provider == "google":
        if not settings.gemini_api_key or not settings.gemini_api_key.get_secret_value().strip():
            missing.append("GEMINI_API_KEY")
    elif primary_provider == "groq":
        if not settings.groq_api_key or not settings.groq_api_key.get_secret_value().strip():
            missing.append("GROQ_API_KEY")

    if not settings.llm_model:
        missing.append("LLM_MODEL")

    if settings.llm_fallback_provider or settings.llm_fallback_model:
        fb_raw = settings.llm_fallback_provider or (
            "groq" if primary_provider == "google" else "google"
        )
        try:
            fb_provider = normalize_provider_name(fb_raw, default="groq")
        except Exception:
            fb_provider = "groq"
        if fb_provider == "groq" and (
            not settings.groq_api_key or not settings.groq_api_key.get_secret_value().strip()
        ):
            missing.append("GROQ_API_KEY")
        elif fb_provider == "google" and (
            not settings.gemini_api_key or not settings.gemini_api_key.get_secret_value().strip()
        ):
            missing.append("GEMINI_API_KEY")
        if not settings.llm_fallback_model:
            missing.append("LLM_FALLBACK_MODEL")

    if not settings.adzuna_app_id or not settings.adzuna_app_id.get_secret_value().strip():
        missing.append("ADZUNA_APP_ID")
    if not settings.adzuna_app_key or not settings.adzuna_app_key.get_secret_value().strip():
        missing.append("ADZUNA_APP_KEY")

    if missing:
        deduped = list(dict.fromkeys(missing))
        raise SystemExit(
            "BLOCKED: Cannot generate genuine live sample runs without real credentials in .env. "
            f"Missing: {', '.join(deduped)}"
        )


def _build_clarification_answers(questions: list[str]) -> list[str]:
    """Map clarification questions dynamically to realistic target role/location/seniority answers."""
    answers: list[str] = []
    for question in questions:
        q_lower = question.lower()
        if any(tok in q_lower for tok in ("city", "metro", "location", "region", "geographic", "where", "texas")):
            answers.append("Austin, Texas")
        elif any(tok in q_lower for tok in ("seniority", "experience", "level", "years")):
            answers.append("Mid-to-Senior (3-5 years)")
        else:
            answers.append("Backend Software Engineer (Python / Go)")
    return answers


def _save_sample_artifacts(
    out_dir: Path,
    *,
    run_input: dict,
    qa_record: dict,
    brief_json: str,
    brief_md: str,
    run_notes: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_input.json").write_text(json.dumps(run_input, indent=2) + "\n", encoding="utf-8")
    (out_dir / "questions_and_answers.json").write_text(json.dumps(qa_record, indent=2) + "\n", encoding="utf-8")
    (out_dir / "brief.json").write_text(brief_json + "\n", encoding="utf-8")
    (out_dir / "brief.md").write_text(brief_md + "\n", encoding="utf-8")
    (out_dir / "run_notes.json").write_text(json.dumps(run_notes, indent=2) + "\n", encoding="utf-8")


def generate_sample_runs(
    *,
    settings: Settings,
    samples_root: Path,
    llm_client: Optional[ScoutLLMClient] = None,
    jobs_client: Optional[JobsAPIClient] = None,
) -> tuple[Path, Path]:
    """Execute the clear and ambiguous workflows end-to-end and write artifacts."""
    db_manager = DatabaseManager(settings.database_path)
    db_manager.initialize_directory()
    db_manager.ensure_search_tables()
    db_manager.ensure_report_tables()
    db_manager.ensure_trace_tables()

    active_llm = llm_client if llm_client is not None else create_llm_client(settings)
    active_jobs = jobs_client if jobs_client is not None else AdzunaClient(settings=settings)
    graph = build_graph(
        settings=settings,
        llm_client=active_llm,
        jobs_client=active_jobs,
        db_manager=db_manager,
        store=create_preference_store(),
    )
    manager = RunManager(graph=graph, settings=settings, db_manager=db_manager)

    # --- Sample 1: Clear Request (Data Analyst, Bangalore) ---
    clear_req = HiringRequest(role="Data Analyst", location="Bangalore", currency="INR")
    print("Running Sample 1 (Clear Request: Data Analyst, Bangalore)...")
    state1 = manager.start_run(clear_req)
    if state1.interruption_type != "search_plan_approval":
        raise RuntimeError(
            f"Expected search_plan_approval for clear request, got {state1.interruption_type}"
        )
    done1 = manager.submit_search_plan_decision(
        state1.run_id,
        SearchPlanDecisionPayload(action="approve"),
    )
    brief1 = manager.get_brief(done1.run_id)
    md1 = manager.get_brief_markdown(done1.run_id)
    clear_dir = samples_root / "clear_request"
    _save_sample_artifacts(
        clear_dir,
        run_input=clear_req.model_dump(mode="json"),
        qa_record={
            "clarification_skipped": True,
            "questions": [],
            "answers": [],
            "note": "Role and location were specific; workflow proceeded straight to search-plan approval.",
        },
        brief_json=brief1.model_dump_json(indent=2),
        brief_md=md1,
        run_notes=brief1.run_notes.model_dump(mode="json"),
    )
    print(f"Sample 1 saved to {clear_dir}")

    # --- Sample 2: Ambiguous Request (Engineer, Texas) ---
    ambig_req = HiringRequest(role="Engineer", location="Texas", currency="USD")
    print("Running Sample 2 (Ambiguous Request: Engineer, Texas)...")
    state2 = manager.start_run(ambig_req)
    if state2.interruption_type != "clarification":
        raise RuntimeError(
            f"Expected clarification interrupt for ambiguous request, got {state2.interruption_type}"
        )

    all_questions: list[str] = []
    all_answers: list[str] = []
    current_state = state2
    rounds = 0
    while current_state.interruption_type == "clarification" and rounds < settings.max_clarification_rounds:
        questions = list(current_state.clarification_questions)
        answers = _build_clarification_answers(questions)
        all_questions.extend(questions)
        all_answers.extend(answers)
        current_state = manager.submit_clarification(
            current_state.run_id,
            ClarificationAnswerPayload(answers=answers),
        )
        rounds += 1

    if current_state.interruption_type != "search_plan_approval":
        raise RuntimeError(
            f"Expected search_plan_approval after clarification, got {current_state.interruption_type}"
        )
    done2 = manager.submit_search_plan_decision(
        current_state.run_id,
        SearchPlanDecisionPayload(action="approve"),
    )
    brief2 = manager.get_brief(done2.run_id)
    md2 = manager.get_brief_markdown(done2.run_id)
    ambig_dir = samples_root / "ambiguous_request"
    _save_sample_artifacts(
        ambig_dir,
        run_input=ambig_req.model_dump(mode="json"),
        qa_record={
            "clarification_skipped": False,
            "thread_id": state2.run_id,
            "questions": all_questions,
            "answers": all_answers,
        },
        brief_json=brief2.model_dump_json(indent=2),
        brief_md=md2,
        run_notes=brief2.run_notes.model_dump(mode="json"),
    )
    print(f"Sample 2 saved to {ambig_dir}")
    return clear_dir, ambig_dir


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    settings = Settings()
    _require_live_credentials(settings)
    generate_sample_runs(settings=settings, samples_root=REPO_ROOT / "samples")


if __name__ == "__main__":
    main()
