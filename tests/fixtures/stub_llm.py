"""Deterministic stub LLM client for automated Batch 2–5 tests (zero live API calls)."""

from __future__ import annotations

import re
from typing import Any, Optional

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from app.core.exceptions import LLMServiceError
from app.models.analysis import BatchSkillExtractionOutput, MarketMetrics, PostingSkillExtraction
from app.models.clarification import ClarityAssessment
from app.models.market_brief import (
    BriefNarrativeDraft,
    HiringRecommendations,
    JDExtractionResult,
)
from app.models.postings import JobPosting
from app.models.requests import HiringRequest
from app.models.search import SearchExpansionPlan, SearchPlan

# Deterministic keyword patterns used only by the offline test stub.
_STUB_SKILL_PATTERNS: list[tuple[str, str]] = [
    (r"\breact native\b", "React Native"),
    (r"\breact(?:\.js|js)?\b", "React"),
    (r"\bpostgresql\b|\bpostgres\b", "Postgres"),
    (r"\bnode\.?js\b|\bnode js\b", "NodeJS"),
    (r"\bjavascript\b|\bjava script\b", "Java Script"),
    (r"\btypescript\b", "TypeScript"),
    (r"\bpytorch\b", "PyTorch"),
    (r"\bpython\b", "Python"),
    (r"\bsql\b", "SQL"),
    (r"\bpower\s*bi\b", "Power BI"),
    (r"\btableau\b", "Tableau"),
    (r"\bdbt\b", "dbt"),
    (r"\bexcel\b", "Excel"),
    (r"\baws\b", "AWS"),
    (r"\bdocker\b", "Docker"),
    (r"\bkubernetes\b|\bk8s\b", "Kubernetes"),
    (r"\bspark\b", "Apache Spark"),
    (r"\bairflow\b", "Apache Airflow"),
    (r"\bfastapi\b", "FastAPI"),
]

_STUB_SALARY_PATTERN = re.compile(
    r"(?:(?:\$|₹|£|€|\b(?:USD|INR|GBP|EUR|CAD|AUD)\b)\s?\d[\d,]*(?:\.\d+)?(?:\s?[kKlL](?:PA|pa)?)?"
    r"(?:\s*(?:-|to|–)\s*(?:\$|₹|£|€|\b(?:USD|INR|GBP|EUR|CAD|AUD)\b)?\s?\d[\d,]*(?:\.\d+)?(?:\s?[kKlL](?:PA|pa)?)?)?)"
    r"|\b\d+(?:\.\d+)?\s*(?:-|to|–)\s*\d+(?:\.\d+)?\s*(?:LPA|lpa|lakhs?\s+per\s+annum)\b",
    re.IGNORECASE,
)


class StubScoutLLMClient:
    """Deterministic implementation of ScoutLLMClient for repeatable offline tests."""

    def __init__(
        self,
        *,
        always_unclear: bool = False,
        expansion_queries_by_round: Optional[dict[int, list[str]]] = None,
        repeat_executed_in_agent: bool = False,
        fail_batch_ids: Optional[set[str]] = None,
        inject_invalid_posting_id: bool = False,
        fail_brief_attempts: int = 0,
        fail_fallback_brief: bool = False,
        has_fallback_model: bool = False,
        fail_jd_extraction: bool = False,
    ) -> None:
        self.always_unclear = always_unclear
        self.expansion_queries_by_round = expansion_queries_by_round or {}
        self.repeat_executed_in_agent = repeat_executed_in_agent
        self.fail_batch_ids: set[str] = set(fail_batch_ids or set())
        self.inject_invalid_posting_id = inject_invalid_posting_id
        self.fail_brief_attempts = fail_brief_attempts
        self.fail_fallback_brief = fail_fallback_brief
        self.has_fallback_model = has_fallback_model
        self.fail_jd_extraction = fail_jd_extraction

        self.clarity_calls: int = 0
        self.plan_calls: int = 0
        self.search_agent_calls: int = 0
        self.expansion_calls: int = 0
        self.skill_extraction_calls: int = 0
        self.brief_primary_calls: int = 0
        self.brief_fallback_calls: int = 0
        self.jd_extraction_calls: int = 0
        self.seen_batch_ids: list[str] = []
        self.bound_tool_names: list[str] = []

    @property
    def fallback_available(self) -> bool:
        return self.has_fallback_model

    def assess_clarity(
        self,
        request: HiringRequest,
        clarification_history: list[dict[str, Any]],
    ) -> ClarityAssessment:
        self.clarity_calls += 1

        if self.always_unclear:
            return ClarityAssessment(
                is_clear=False,
                reason="The hiring request is still too broad to run a reliable search.",
                questions=[
                    "Which specific job discipline are you hiring for?",
                    "Which specific city or metro area should be targeted?",
                ],
                missing_information=["specific discipline", "city scope"],
            )

        role_lower = request.role.strip().lower()
        loc_lower = request.location.strip().lower()

        is_broad_role = role_lower in {"engineer", "manager", "developer", "consultant", "analyst"}
        is_broad_loc = loc_lower in {"texas", "india", "usa", "us", "remote"}

        if not is_broad_role and not is_broad_loc:
            return ClarityAssessment(
                is_clear=True,
                reason=f"Role '{request.role}' and location '{request.location}' are sufficiently specific.",
                questions=[],
                missing_information=[],
            )

        all_answers_text = " ".join(
            ans
            for entry in clarification_history
            for ans in entry.get("answers", [])
        ).lower()

        if clarification_history and any(
            keyword in all_answers_text
            for keyword in ("software", "backend", "mechanical", "civil", "austin", "dallas", "houston", "all of texas")
        ):
            return ClarityAssessment(
                is_clear=True,
                reason="Clarification answers resolved the role specialization and location scope.",
                questions=[],
                missing_information=[],
            )

        questions: list[str] = []
        missing: list[str] = []
        if is_broad_role:
            questions.append(
                f"Which type of {request.role.lower()} are you hiring (e.g., software, mechanical, or civil)?"
            )
            missing.append("role specialization")
        if is_broad_loc:
            questions.append(
                f"Should the search cover all of {request.location} or a specific city (e.g., Austin, Dallas)?"
            )
            missing.append("geographic scope")

        return ClarityAssessment(
            is_clear=False,
            reason="The job role and/or location need narrowing before searching job boards.",
            questions=questions[:3],
            missing_information=missing,
        )

    def generate_search_plan(
        self,
        request: HiringRequest,
        clarification_history: list[dict[str, Any]],
        default_date_range_days: int,
        default_target_postings: int,
    ) -> SearchPlan:
        self.plan_calls += 1

        primary_title = request.role
        alt_titles: list[str] = []
        location = request.location

        if request.role.strip().lower() == "data analyst":
            alt_titles = ["Business Data Analyst", "Reporting Analyst"]
            keywords = ["SQL", "Python", "Power BI"]
        else:
            answers_text = " ".join(
                ans
                for entry in clarification_history
                for ans in entry.get("answers", [])
            )
            lower_ans = answers_text.lower()
            if "software" in lower_ans:
                primary_title = "Software Engineer"
                alt_titles = ["Backend Software Engineer", "Full Stack Engineer"]
                keywords = ["Python", "APIs", "Cloud"]
            else:
                alt_titles = [f"Senior {request.role}"]
                keywords = [request.role]

            if "austin" in lower_ans:
                location = "Austin, Texas"
            elif "dallas" in lower_ans:
                location = "Dallas, Texas"

        return SearchPlan(
            primary_title=primary_title,
            alternative_titles=alt_titles,
            location=location,
            seniority=request.seniority,
            work_mode=request.work_mode,
            date_range_days=default_date_range_days,
            target_postings=default_target_postings,
            search_keywords=keywords,
            search_rationale=(
                f"Targeted plan for {primary_title} in {location} over the last "
                f"{default_date_range_days} days."
            ),
        )

    def invoke_search_agent(
        self,
        messages: list[BaseMessage],
        tools: list[Any],
    ) -> AIMessage:
        """Return genuine LangChain AIMessage tool calls on turn 1, then stop after ToolMessages."""
        self.search_agent_calls += 1
        self.bound_tool_names = [getattr(t, "name", str(t)) for t in tools]

        has_tool_results = any(isinstance(msg, ToolMessage) for msg in messages)
        if has_tool_results:
            return AIMessage(
                content="Completed executing the planned job search tool calls for this pass."
            )

        human_text = "\n".join(
            str(msg.content) for msg in messages if getattr(msg, "type", "") == "human"
        )
        location_match = re.search(r"Approved location:\s*(.+)", human_text)
        days_match = re.search(r"Date range \(days\):\s*(\d+)", human_text)
        queries_match = re.search(r"Queries to run in this pass:\s*(.+)", human_text)
        executed_match = re.search(r"Already executed queries \(do NOT repeat\):\s*(.+)", human_text)

        location = location_match.group(1).strip() if location_match else "Bangalore"
        date_range_days = int(days_match.group(1)) if days_match else 30

        raw_queries = queries_match.group(1).strip() if queries_match else ""
        planned = (
            [q.strip() for q in raw_queries.split(",") if q.strip()]
            if raw_queries and raw_queries.lower() != "none"
            else []
        )

        raw_executed = executed_match.group(1).strip() if executed_match else ""
        executed_lower = (
            {q.strip().lower() for q in raw_executed.split(",") if q.strip()}
            if raw_executed and raw_executed.lower() != "none"
            else set()
        )

        tool_name = self.bound_tool_names[0] if self.bound_tool_names else "search_jobs"
        tool_calls: list[dict[str, Any]] = []
        for idx, query in enumerate(planned):
            if not self.repeat_executed_in_agent and query.lower() in executed_lower:
                continue
            tool_calls.append(
                {
                    "name": tool_name,
                    "args": {
                        "query": query,
                        "location": location,
                        "date_range_days": date_range_days,
                        "max_results": 50,
                    },
                    "id": f"call_stub_{self.search_agent_calls}_{idx}",
                }
            )

        if not tool_calls:
            return AIMessage(content="No remaining unexecuted queries for this pass.")

        return AIMessage(content="", tool_calls=tool_calls)

    def propose_search_expansion(
        self,
        search_plan: SearchPlan,
        executed_queries: list[str],
        current_count: int,
        target_count: int,
        expansion_round: int,
    ) -> SearchExpansionPlan:
        """Propose fresh, role-relevant queries while preserving location and user constraints."""
        self.expansion_calls += 1
        executed_lower = {q.strip().lower() for q in executed_queries}

        if expansion_round in self.expansion_queries_by_round:
            candidates = list(self.expansion_queries_by_round[expansion_round])
        else:
            primary = search_plan.primary_title
            if expansion_round == 1:
                candidates = [
                    f"BI {primary}",
                    f"Analytics {primary}",
                ]
            else:
                candidates = [
                    f"Product {primary}",
                    f"Operations {primary}",
                ]

        fresh = [q for q in candidates if q.strip().lower() not in executed_lower]
        return SearchExpansionPlan(
            additional_queries=fresh[:3],
            rationale=(
                f"Expansion round {expansion_round}: collected {current_count}/{target_count} "
                f"relevant postings; broadening with closely related role variants in "
                f"'{search_plan.location}'."
            ),
            preserved_location=search_plan.location,
        )

    def extract_skills_for_batch(
        self,
        batch_id: str,
        postings: list[JobPosting],
        role: str,
        location: str,
    ) -> BatchSkillExtractionOutput:
        """Deterministically extract explicitly mentioned skills from each posting's text."""
        self.skill_extraction_calls += 1
        self.seen_batch_ids.append(batch_id)

        if batch_id in self.fail_batch_ids:
            raise LLMServiceError(f"Simulated LLM failure for batch '{batch_id}'.")

        extractions: list[PostingSkillExtraction] = []
        for posting in postings:
            text = f"{posting.title} {posting.description or ''}"
            lower_text = text.lower()
            found: list[str] = []
            temp_text = lower_text
            for pattern, label in _STUB_SKILL_PATTERNS:
                if re.search(pattern, temp_text):
                    found.append(label)
                    if label == "React Native":
                        temp_text = re.sub(r"\breact native\b", " ", temp_text)
            extractions.append(
                PostingSkillExtraction(
                    posting_id=posting.posting_id,
                    skills=found,
                    evidence_excerpt=(posting.description or posting.title)[:120],
                    status="extracted",
                )
            )

        if self.inject_invalid_posting_id:
            extractions.append(
                PostingSkillExtraction(
                    posting_id="hallucinated_id_999",
                    skills=["Python", "SQL"],
                    evidence_excerpt="Fabricated posting reference for testing.",
                    status="extracted",
                )
            )

        return BatchSkillExtractionOutput(extractions=extractions)

    def generate_brief_narrative(
        self,
        *,
        request: HiringRequest,
        metrics: MarketMetrics,
        recommendations: HiringRecommendations,
        corrective_error: Optional[str] = None,
        use_fallback: bool = False,
    ) -> BriefNarrativeDraft:
        """Deterministic narrative synthesis with configurable primary/fallback failure hooks."""
        if use_fallback:
            self.brief_fallback_calls += 1
            if self.fail_fallback_brief:
                raise LLMServiceError("Simulated fallback model failure during brief generation.")
        else:
            self.brief_primary_calls += 1
            if self.brief_primary_calls <= self.fail_brief_attempts:
                raise LLMServiceError(
                    f"Simulated primary model failure on attempt {self.brief_primary_calls}."
                )

        total = metrics.demand.total_relevant_postings
        employers = metrics.demand.unique_employers_count
        comp = metrics.compensation
        outlook_label = (
            metrics.hiring_outlook.get("classification", "Competitive")
            if isinstance(metrics.hiring_outlook, dict)
            else "Competitive"
        )
        top_skills = ", ".join(recommendations.recommended_skills[:3]) or "no recurring skills identified"
        summary = (
            f"Analysis of {total} relevant postings across {employers} unique employers for "
            f"{request.role} in {request.location} shows a {outlook_label} posting-side hiring outlook "
            f"(reflecting job-ad demand rather than candidate supply). "
            f"Non-predicted salary data appeared in {comp.disclosure_rate_pct:.1f}% of postings "
            f"({comp.valid_comparable_count} comparable observations), with top requested skills "
            f"including {top_skills}."
        )
        return BriefNarrativeDraft(summary=summary)

    def extract_jd_details(self, existing_jd: str) -> JDExtractionResult:
        """Deterministically extract explicitly mentioned skills and genuine compensation from a JD."""
        self.jd_extraction_calls += 1
        if self.fail_jd_extraction:
            raise LLMServiceError("Simulated JD extraction failure.")

        lower_text = existing_jd.lower()
        found: list[str] = []
        temp_text = lower_text
        for pattern, label in _STUB_SKILL_PATTERNS:
            if re.search(pattern, temp_text):
                found.append(label)
                if label == "React Native":
                    temp_text = re.sub(r"\breact native\b", " ", temp_text)

        match = _STUB_SALARY_PATTERN.search(existing_jd)
        has_comp = match is not None
        excerpt = match.group(0).strip() if match else None
        first_line = next((line.strip() for line in existing_jd.splitlines() if line.strip()), "")
        return JDExtractionResult(
            extracted_skills=found,
            weakly_mentioned_skills=[],
            has_compensation_statement=has_comp,
            detected_compensation_text=excerpt,
            jd_summary=(first_line[:160] or "Existing job description provided for market audit."),
        )
