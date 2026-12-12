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

from dotenv import load_dotenv

# Ensure repository root is importable when invoked directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import Settings
from app.graph.builder import build_scout_graph
from app.models.clarification import ClarificationAnswerPayload
from app.models.requests import HiringRequest
from app.models.search import SearchPlanDecisionPayload
from app.services.job_search.adzuna_client import AdzunaClient
from app.services.llm.factory import create_llm_client
from app.services.memory.store import create_preference_store
from app.services.runs.manager import RunManager
from app.storage.database import DatabaseManager


def _require_live_credentials(settings: Settings) -> None:
    missing: list[str] = []
    if not settings.gemini_api_key or not settings.gemini_api_key.get_secret_value().strip():
        missing.append("GEMINI_API_KEY")
    if not settings.llm_model:
        missing.append("LLM_MODEL")
    if not settings.adzuna_app_id or not settings.adzuna_app_id.get_secret_value().strip():
        missing.append("ADZUNA_APP_ID")
    if not settings.adzuna_app_key or not settings.adzuna_app_key.get_secret_value().strip():
        missing.append("ADZUNA_APP_KEY")

    if missing:
        raise SystemExit(
            "BLOCKED: Cannot generate genuine live sample runs without real credentials in .env. "
            f"Missing: {', '.join(missing)}"
        )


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


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    settings = Settings()
    _require_live_credentials(settings)

    db_manager = DatabaseManager(settings.database_path)
    llm_client = create_llm_client(settings)
    jobs_client = AdzunaClient(settings=settings)
    graph = build_scout_graph(
        settings=settings,
        llm_client=llm_client,
        jobs_client=jobs_client,
        db_manager=db_manager,
        store=create_preference_store(),
    )
    manager = RunManager(graph=graph, settings=settings, db_manager=db_manager)

    samples_root = REPO_ROOT / "samples"

    # --- Sample 1: Clear Request (Data Analyst, Bangalore) ---
    clear_req = HiringRequest(role="Data Analyst", location="Bangalore", currency="INR")
    print("Running Sample 1 (Clear Request: Data Analyst, Bangalore)...")
    state1 = manager.start_run(clear_req)
    if state1.interruption_type != "search_plan_approval":
        raise RuntimeError(f"Expected search_plan_approval for clear request, got {state1.interruption_type}")
    done1 = manager.submit_search_plan_decision(
        state1.run_id,
        SearchPlanDecisionPayload(action="approve"),
    )
    brief1 = manager.get_brief(done1.run_id)
    md1 = manager.get_brief_markdown(done1.run_id)
    _save_sample_artifacts(
        samples_root / "clear_request",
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
    print(f"Sample 1 saved to {samples_root / 'clear_request'}")

    # --- Sample 2: Ambiguous Request (Engineer, Texas) ---
    ambig_req = HiringRequest(role="Engineer", location="Texas", currency="USD")
    print("Running Sample 2 (Ambiguous Request: Engineer, Texas)...")
    state2 = manager.start_run(ambig_req)
    if state2.interruption_type != "clarification":
        raise RuntimeError(f"Expected clarification interrupt for ambiguous request, got {state2.interruption_type}")
    questions = list(state2.clarification_questions)
    default_answers = [
        "Backend Software Engineer (Python / Go)" if i == 0 else "Austin, Texas"
        for i in range(len(questions))
    ]
    resumed2 = manager.submit_clarification(
        state2.run_id,
        ClarificationAnswerPayload(answers=default_answers),
    )
    if resumed2.interruption_type != "search_plan_approval":
        raise RuntimeError(f"Expected search_plan_approval after clarification, got {resumed2.interruption_type}")
    done2 = manager.submit_search_plan_decision(
        resumed2.run_id,
        SearchPlanDecisionPayload(action="approve"),
    )
    brief2 = manager.get_brief(done2.run_id)
    md2 = manager.get_brief_markdown(done2.run_id)
    _save_sample_artifacts(
        samples_root / "ambiguous_request",
        run_input=ambig_req.model_dump(mode="json"),
        qa_record={
            "clarification_skipped": False,
            "thread_id": state2.run_id,
            "questions": questions,
            "answers": default_answers,
        },
        brief_json=brief2.model_dump_json(indent=2),
        brief_md=md2,
        run_notes=brief2.run_notes.model_dump(mode="json"),
    )
    print(f"Sample 2 saved to {samples_root / 'ambiguous_request'}")


if __name__ == "__main__":
    main()
