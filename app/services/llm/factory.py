"""Centralized dual-provider LLM factory (Google Gemini primary + Groq Cloud fallback).

The application can start without API keys; credential and model validation
occurs lazily when an actual LLM operation is invoked. Automated tests inject
deterministic stub implementations of ``ScoutLLMClient`` or mock chat models so
no live API calls are ever made during offline test runs.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Protocol, TypeVar, runtime_checkable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from app.core.config import Settings
from app.core.exceptions import ConfigurationError, LLMServiceError
from app.models.analysis import BatchSkillExtractionOutput, MarketMetrics
from app.models.clarification import ClarityAssessment
from app.models.market_brief import (
    BriefNarrativeDraft,
    HiringRecommendations,
    JDExtractionResult,
)
from app.models.postings import JobPosting
from app.models.requests import HiringRequest
from app.models.search import SearchExpansionPlan, SearchPlan

logger = logging.getLogger("talent_market_scout.services.llm")

T = TypeVar("T")

_GEMINI_ALIASES = {"google", "gemini", "google-genai", "google_genai"}
_GROQ_ALIASES = {"groq", "groq-cloud", "groq_cloud"}


def normalize_provider_name(provider: Optional[str], *, default: str = "google") -> str:
    """Normalize provider aliases to canonical ``'google'`` or ``'groq'``."""
    raw = (provider or default).strip().lower()
    if raw in _GEMINI_ALIASES:
        return "google"
    if raw in _GROQ_ALIASES:
        return "groq"
    raise ConfigurationError(
        f"Unsupported LLM provider '{raw}'. Supported providers are 'google' (Gemini) and 'groq'.",
        details={"configured_provider": raw},
    )


def classify_llm_error(exc: Exception) -> str:
    """Classify an LLM exception to drive bounded retries and cross-provider fallback.

    Returns one of: ``'auth'``, ``'rate_limit'``, ``'timeout'``, ``'capability'``,
    ``'validation'``, or ``'transient'``.
    """
    msg = str(exc).lower()
    exc_name = type(exc).__name__.lower()

    if any(tok in msg for tok in ("401", "403", "unauthorized", "invalid api key", "api_key_invalid", "authentication", "permission denied")):
        return "auth"
    if any(tok in msg for tok in ("429", "rate limit", "rate_limit", "resource_exhausted", "quota", "too many requests")):
        return "rate_limit"
    if "timeout" in msg or "timed out" in msg or "timeout" in exc_name:
        return "timeout"
    if any(tok in msg for tok in ("tool_use", "tool calling", "tools are not supported", "does not support tools", "structured output is not supported", "json_schema")):
        return "capability"
    if "validation" in exc_name or "validation error" in msg or "jsondecodeerror" in exc_name:
        return "validation"
    return "transient"


@runtime_checkable
class ScoutLLMClient(Protocol):
    """Protocol implemented by runtime LLM providers and deterministic test stubs."""

    def assess_clarity(
        self,
        request: HiringRequest,
        clarification_history: list[dict[str, Any]],
    ) -> ClarityAssessment:
        """Evaluate whether a hiring request is specific enough to plan a search."""
        ...

    def generate_search_plan(
        self,
        request: HiringRequest,
        clarification_history: list[dict[str, Any]],
        default_date_range_days: int,
        default_target_postings: int,
    ) -> SearchPlan:
        """Generate a validated SearchPlan from the clarified hiring request."""
        ...

    def invoke_search_agent(
        self,
        messages: list[BaseMessage],
        tools: list[Any],
    ) -> AIMessage:
        """Invoke the LLM with bound LangChain tools so the model decides tool calls."""
        ...

    def propose_search_expansion(
        self,
        search_plan: SearchPlan,
        executed_queries: list[str],
        current_count: int,
        target_count: int,
        expansion_round: int,
    ) -> SearchExpansionPlan:
        """Propose 1-3 new, role-relevant queries when initial results are insufficient."""
        ...

    def extract_skills_for_batch(
        self,
        batch_id: str,
        postings: list[JobPosting],
        role: str,
        location: str,
    ) -> BatchSkillExtractionOutput:
        """Extract explicitly mentioned skills for one bounded batch of job postings."""
        ...

    def generate_brief_narrative(
        self,
        *,
        request: HiringRequest,
        metrics: MarketMetrics,
        recommendations: HiringRecommendations,
        corrective_error: Optional[str] = None,
        use_fallback: bool = False,
    ) -> BriefNarrativeDraft:
        """Generate structured narrative summary wording grounded in Python MarketMetrics."""
        ...

    def extract_jd_details(self, existing_jd: str) -> JDExtractionResult:
        """Extract skills and compensation statements from a user-provided existing JD."""
        ...


def _format_request_context(
    request: HiringRequest,
    clarification_history: list[dict[str, Any]],
) -> str:
    """Build a safe, concise prompt context (never logs full existing_jd)."""
    lines = [
        f"Role: {request.role}",
        f"Location: {request.location}",
    ]
    if request.seniority:
        lines.append(f"Seniority: {request.seniority}")
    if request.work_mode:
        lines.append(f"Work arrangement: {request.work_mode}")
    if request.currency:
        lines.append(f"Preferred currency: {request.currency}")
    if request.employment_type:
        lines.append(f"Employment type: {request.employment_type}")
    if request.additional_requirements:
        lines.append(f"Additional requirements: {request.additional_requirements}")
    if request.existing_jd:
        lines.append("Existing draft JD: Provided by user (used for market-gap audit).")

    if clarification_history:
        lines.append("\nPrevious clarification Q&A:")
        for entry in clarification_history:
            round_num = entry.get("round", "?")
            questions = entry.get("questions", [])
            answers = entry.get("answers", [])
            lines.append(f"Round {round_num}:")
            for idx, question in enumerate(questions):
                answer = answers[idx] if idx < len(answers) else "(no answer)"
                lines.append(f"  Q: {question}")
                lines.append(f"  A: {answer}")

    return "\n".join(lines)


class UnifiedLLMClient:
    """Unified runtime LLM client supporting Google Gemini (primary) and Groq Cloud (fallback).

    Execution flow for eligible runtime operations:
    Primary Provider (Gemini) -> bounded retry -> Fallback Provider (Groq, if configured)
    -> raise structured LLMServiceError (letting BriefGenerator trigger deterministic fallback).
    """

    def __init__(
        self,
        settings: Settings,
        *,
        primary_model_override: Optional[Any] = None,
        fallback_model_override: Optional[Any] = None,
    ) -> None:
        self._settings = settings
        self._chat_model: Optional[Any] = primary_model_override
        self._fallback_chat_model: Optional[Any] = fallback_model_override
        self.last_provider_used: Optional[str] = None
        self.last_fallback_reason: Optional[str] = None

    @property
    def primary_provider(self) -> str:
        return normalize_provider_name(self._settings.llm_provider, default="google")

    @property
    def fallback_provider(self) -> Optional[str]:
        if self._settings.llm_fallback_provider:
            return normalize_provider_name(self._settings.llm_fallback_provider)
        if self._settings.llm_fallback_model:
            return self.primary_provider
        return None

    @property
    def fallback_available(self) -> bool:
        if self._fallback_chat_model is not None:
            return True
        if not self._settings.llm_fallback_model:
            return False
        fb_provider = self.fallback_provider
        if fb_provider == "groq":
            return bool(self._settings.groq_api_key and self._settings.groq_api_key.get_secret_value().strip())
        if fb_provider == "google":
            return bool(self._settings.gemini_api_key and self._settings.gemini_api_key.get_secret_value().strip())
        return False

    def _build_gemini_model(self, model_name: Optional[str], env_var_name: str) -> Any:
        if not model_name:
            raise ConfigurationError(
                f"{env_var_name} is not configured. Set {env_var_name} in your .env file before running live LLM calls.",
                details={"missing_env_var": env_var_name, "provider": "google"},
            )
        if not self._settings.gemini_api_key or not self._settings.gemini_api_key.get_secret_value().strip():
            raise ConfigurationError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in your .env file before running live LLM calls.",
                details={"missing_env_var": "GEMINI_API_KEY", "provider": "google"},
            )

        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=self._settings.gemini_api_key.get_secret_value(),
                temperature=0.1,
                timeout=self._settings.llm_timeout_seconds,
            )
        except ConfigurationError:
            raise
        except Exception as exc:
            logger.error("Failed to initialize ChatGoogleGenerativeAI: %s", exc)
            raise LLMServiceError(
                "Could not initialize the configured Google Gemini chat model."
            ) from exc

    def _build_groq_model(self, model_name: Optional[str], env_var_name: str) -> Any:
        if not model_name:
            raise ConfigurationError(
                f"{env_var_name} is not configured for Groq. Set {env_var_name} in your .env file.",
                details={"missing_env_var": env_var_name, "provider": "groq"},
            )
        if not self._settings.groq_api_key or not self._settings.groq_api_key.get_secret_value().strip():
            raise ConfigurationError(
                "GROQ_API_KEY is not configured. Set GROQ_API_KEY in your .env file (https://console.groq.com/keys).",
                details={"missing_env_var": "GROQ_API_KEY", "provider": "groq"},
            )

        try:
            from langchain_groq import ChatGroq

            return ChatGroq(
                model=model_name,
                groq_api_key=self._settings.groq_api_key.get_secret_value(),
                temperature=0.1,
                timeout=self._settings.llm_timeout_seconds,
            )
        except ImportError as exc:
            raise ConfigurationError(
                "langchain-groq is not installed. Run `pip install langchain-groq` to enable Groq fallback.",
                details={"missing_package": "langchain-groq", "provider": "groq"},
            ) from exc
        except ConfigurationError:
            raise
        except Exception as exc:
            logger.error("Failed to initialize ChatGroq: %s", exc)
            raise LLMServiceError(
                "Could not initialize the configured Groq chat model."
            ) from exc

    def _build_provider_model(
        self,
        provider: str,
        model_name: Optional[str],
        env_var_name: str,
    ) -> Any:
        canonical = normalize_provider_name(provider)
        if canonical == "google":
            return self._build_gemini_model(model_name, env_var_name)
        return self._build_groq_model(model_name, env_var_name)

    def _get_chat_model(self, *, use_fallback: bool = False) -> Any:
        """Lazily initialize and return the primary (Gemini) or fallback (Groq/Gemini) model."""
        if use_fallback:
            if self._fallback_chat_model is None:
                fb_provider = self.fallback_provider
                if not fb_provider:
                    raise ConfigurationError(
                        "No fallback LLM provider or model is configured.",
                        details={"missing_env_var": "LLM_FALLBACK_MODEL"},
                    )
                self._fallback_chat_model = self._build_provider_model(
                    fb_provider,
                    self._settings.llm_fallback_model,
                    "LLM_FALLBACK_MODEL",
                )
                logger.info(
                    "Initialized fallback chat model for provider='%s', model='%s'.",
                    fb_provider,
                    self._settings.llm_fallback_model,
                )
            return self._fallback_chat_model

        if self._chat_model is None:
            provider = self.primary_provider
            self._chat_model = self._build_provider_model(
                provider,
                self._settings.llm_model,
                "LLM_MODEL",
            )
            logger.info(
                "Initialized primary chat model for provider='%s', model='%s'.",
                provider,
                self._settings.llm_model,
            )
        return self._chat_model

    def _invoke_structured(
        self,
        *,
        schema: type[BaseModel],
        messages: list[BaseMessage],
        operation: str,
        use_fallback: bool = False,
        allow_cross_provider_fallback: bool = True,
    ) -> Any:
        """Invoke structured output with bounded primary retries and optional cross-provider fallback."""
        if use_fallback:
            model = self._get_chat_model(use_fallback=True)
            return self._run_structured_call(model, schema, messages, operation, provider_label=self.fallback_provider or "fallback")

        primary_label = self.primary_provider
        max_retries = self._settings.llm_primary_max_retries
        last_exc: Optional[Exception] = None
        last_category = "transient"

        for attempt in range(max_retries + 1):
            try:
                model = self._get_chat_model(use_fallback=False)
                result = self._run_structured_call(model, schema, messages, operation, provider_label=primary_label)
                self.last_provider_used = primary_label
                self.last_fallback_reason = None
                return result
            except ConfigurationError:
                raise
            except Exception as exc:
                last_exc = exc
                last_category = classify_llm_error(exc)
                logger.warning(
                    "LLM %s failed on provider='%s' (attempt %d/%d, category=%s).",
                    operation,
                    primary_label,
                    attempt + 1,
                    max_retries + 1,
                    last_category,
                )
                # Do not retry non-recoverable auth or capability errors on the same provider
                if last_category in {"auth", "capability"}:
                    break

        if allow_cross_provider_fallback and self.fallback_available and last_category in {
            "auth",
            "capability",
            "rate_limit",
            "timeout",
            "transient",
            "validation",
        }:
            fb_label = self.fallback_provider or "fallback"
            logger.warning(
                "Activating fallback provider='%s' for %s after primary failure (category=%s).",
                fb_label,
                operation,
                last_category,
            )
            try:
                fb_model = self._get_chat_model(use_fallback=True)
                result = self._run_structured_call(fb_model, schema, messages, operation, provider_label=fb_label)
                self.last_provider_used = fb_label
                self.last_fallback_reason = f"primary_{last_category}"
                return result
            except ConfigurationError:
                raise
            except Exception as fb_exc:
                fb_cat = classify_llm_error(fb_exc)
                logger.error(
                    "Fallback provider='%s' also failed for %s (category=%s).",
                    fb_label,
                    operation,
                    fb_cat,
                )
                raise LLMServiceError(
                    f"{operation} failed on both primary ({primary_label}: {last_category}) "
                    f"and fallback ({fb_label}: {fb_cat}) providers.",
                    details={"primary_category": last_category, "fallback_category": fb_cat},
                ) from fb_exc

        raise LLMServiceError(
            f"{operation} failed on provider '{primary_label}' (category={last_category}).",
            details={"provider": primary_label, "error_category": last_category},
        ) from last_exc

    def _run_structured_call(
        self,
        model: Any,
        schema: type[BaseModel],
        messages: list[BaseMessage],
        operation: str,
        *,
        provider_label: str,
    ) -> Any:
        if not hasattr(model, "with_structured_output"):
            raise LLMServiceError(
                f"Configured model on provider '{provider_label}' does not support structured output for {operation}.",
                details={"provider": provider_label, "error_category": "capability"},
            )
        structured_model = model.with_structured_output(schema)
        raw = structured_model.invoke(messages)
        return schema.model_validate(raw)

    def assess_clarity(
        self,
        request: HiringRequest,
        clarification_history: list[dict[str, Any]],
    ) -> ClarityAssessment:
        """Assess whether the hiring request is clear or requires 1-3 clarifying questions."""
        system_prompt = (
            "You are a talent market research analyst for HireStack. "
            "Evaluate whether the hiring request has a sufficiently specific job role "
            "and geographic location to run a real job market search.\n"
            "Rules:\n"
            "1. If the role and location are reasonably specific (e.g., 'Data Analyst' in 'Bangalore'), "
            "set is_clear=true and return an empty questions list. Do NOT ask about optional fields "
            "like seniority, currency, or work mode unless the core role or location is genuinely ambiguous.\n"
            "2. If the role is overly broad (e.g., 'Engineer', 'Manager', 'Consultant') or the location "
            "scope is ambiguous (e.g., an entire state or country like 'Texas' when a metro area might be intended), "
            "set is_clear=false and ask 1 to 3 concise, targeted clarifying questions.\n"
            "3. Incorporate any previous clarification Q&A when reassessing."
        )
        human_prompt = _format_request_context(request, clarification_history)
        return self._invoke_structured(
            schema=ClarityAssessment,
            messages=[SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)],
            operation="clarity_assessment",
        )

    def generate_search_plan(
        self,
        request: HiringRequest,
        clarification_history: list[dict[str, Any]],
        default_date_range_days: int,
        default_target_postings: int,
    ) -> SearchPlan:
        """Generate a structured, validated SearchPlan using configured defaults."""
        system_prompt = (
            "You are a talent market research planner for HireStack. "
            "Generate a focused, realistic SearchPlan for querying real job boards.\n"
            f"Use date_range_days={default_date_range_days} and target_postings={default_target_postings} "
            "unless the user explicitly requested different values.\n"
            "Rules:\n"
            "1. Set primary_title to the clearest canonical job title reflecting the request and clarifications.\n"
            "2. Propose 1 to 3 closely related alternative_titles (never duplicate primary_title, never add unrelated roles).\n"
            "3. Set location accurately based on the request and any clarified city/region.\n"
            "4. Preserve optional seniority and work_mode if specified.\n"
            "5. Provide concise search_keywords and a brief search_rationale."
        )
        human_prompt = _format_request_context(request, clarification_history)
        return self._invoke_structured(
            schema=SearchPlan,
            messages=[SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)],
            operation="search_plan_generation",
        )

    def invoke_search_agent(
        self,
        messages: list[BaseMessage],
        tools: list[Any],
    ) -> AIMessage:
        """Bind LangChain tools to primary model (or Groq fallback if supported) for job search."""
        primary_label = self.primary_provider
        max_retries = self._settings.llm_primary_max_retries
        last_exc: Optional[Exception] = None
        last_category = "transient"

        for attempt in range(max_retries + 1):
            try:
                model = self._get_chat_model(use_fallback=False)
                response = self._run_tool_call(model, messages, tools, provider_label=primary_label)
                self.last_provider_used = primary_label
                self.last_fallback_reason = None
                return response
            except ConfigurationError:
                raise
            except Exception as exc:
                last_exc = exc
                last_category = classify_llm_error(exc)
                logger.warning(
                    "Search-agent tool call failed on provider='%s' (attempt %d/%d, category=%s).",
                    primary_label,
                    attempt + 1,
                    max_retries + 1,
                    last_category,
                )
                if last_category in {"auth", "capability"}:
                    break

        if self.fallback_available and last_category in {
            "auth",
            "capability",
            "rate_limit",
            "timeout",
            "transient",
        }:
            fb_label = self.fallback_provider or "fallback"
            try:
                fb_model = self._get_chat_model(use_fallback=True)
                response = self._run_tool_call(fb_model, messages, tools, provider_label=fb_label)
                self.last_provider_used = fb_label
                self.last_fallback_reason = f"primary_{last_category}"
                return response
            except ConfigurationError:
                raise
            except Exception as fb_exc:
                fb_cat = classify_llm_error(fb_exc)
                raise LLMServiceError(
                    f"Search agent tool calling failed on primary ({primary_label}: {last_category}) "
                    f"and fallback ({fb_label}: {fb_cat}).",
                    details={"primary_category": last_category, "fallback_category": fb_cat},
                ) from fb_exc

        raise LLMServiceError(
            f"Search agent failed on provider '{primary_label}' (category={last_category}).",
            details={"provider": primary_label, "error_category": last_category},
        ) from last_exc

    def _run_tool_call(
        self,
        model: Any,
        messages: list[BaseMessage],
        tools: list[Any],
        *,
        provider_label: str,
    ) -> AIMessage:
        if not hasattr(model, "bind_tools"):
            raise LLMServiceError(
                f"Configured model on provider '{provider_label}' does not support tool calling.",
                details={"provider": provider_label, "error_category": "capability"},
            )
        bound_model = model.bind_tools(tools)
        response = bound_model.invoke(messages)
        if not isinstance(response, AIMessage):
            raise LLMServiceError(
                f"Search agent model on provider '{provider_label}' did not return an AIMessage."
            )
        return response

    def propose_search_expansion(
        self,
        search_plan: SearchPlan,
        executed_queries: list[str],
        current_count: int,
        target_count: int,
        expansion_round: int,
    ) -> SearchExpansionPlan:
        """Generate up to 3 new, role-relevant queries without repeating prior queries."""
        system_prompt = (
            "You are a talent market researcher for HireStack conducting a controlled search expansion.\n"
            "Rules:\n"
            "1. Propose 1 to 3 closely related job-title or skill-focused queries that have NOT been executed yet.\n"
            "2. NEVER repeat any query already in executed_queries.\n"
            "3. NEVER change the approved location or turn a specialized role into a generic unrelated category.\n"
            "4. If no genuinely relevant new queries exist, return an empty additional_queries list and explain why."
        )
        human_prompt = (
            f"Approved primary title: {search_plan.primary_title}\n"
            f"Approved alternative titles: {', '.join(search_plan.alternative_titles) or 'None'}\n"
            f"Approved location: {search_plan.location}\n"
            f"Seniority: {search_plan.seniority or 'Not specified'}\n"
            f"Work mode: {search_plan.work_mode or 'Not specified'}\n"
            f"Already executed queries: {', '.join(executed_queries) or 'None'}\n"
            f"Current relevant postings: {current_count} (minimum target: {target_count})\n"
            f"Expansion round: {expansion_round}"
        )
        return self._invoke_structured(
            schema=SearchExpansionPlan,
            messages=[SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)],
            operation="search_expansion",
        )

    def extract_skills_for_batch(
        self,
        batch_id: str,
        postings: list[JobPosting],
        role: str,
        location: str,
    ) -> BatchSkillExtractionOutput:
        """Extract explicitly requested skills from each posting snippet in a batch."""
        system_prompt = (
            "You are a talent market analyst for HireStack extracting explicitly requested skills "
            "from job posting snippets.\n"
            "Rules:\n"
            "1. Only extract skills explicitly mentioned in the posting title or description snippet.\n"
            "2. NEVER infer unstated skills and NEVER invent posting_ids.\n"
            "3. Return each posting_id verbatim from the input batch.\n"
            "4. If a posting snippet mentions no specific skills, return an empty skills list for that posting_id.\n"
            "5. Do not compute counts or statistics — Python handles aggregation."
        )
        items_text = []
        for p in postings:
            snippet = (p.description or "").strip()[:800]
            items_text.append(
                f"- posting_id: {p.posting_id}\n"
                f"  title: {p.title}\n"
                f"  snippet: {snippet or '(no description snippet provided)'}"
            )
        human_prompt = (
            f"Batch ID: {batch_id}\n"
            f"Target role: {role}\n"
            f"Target location: {location}\n"
            f"Postings ({len(postings)}):\n" + "\n".join(items_text)
        )
        return self._invoke_structured(
            schema=BatchSkillExtractionOutput,
            messages=[SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)],
            operation=f"skill_extraction:{batch_id}",
        )

    def generate_brief_narrative(
        self,
        *,
        request: HiringRequest,
        metrics: MarketMetrics,
        recommendations: HiringRecommendations,
        corrective_error: Optional[str] = None,
        use_fallback: bool = False,
    ) -> BriefNarrativeDraft:
        """Generate structured 2-3 sentence summary wording grounded strictly in MarketMetrics."""
        comp = metrics.compensation
        obs_word = "observation" if comp.valid_comparable_count == 1 else "observations"
        top_skill_pct = max((sf.percentage for sf in metrics.top_skills), default=0.0)
        low_skill_signal = metrics.demand.total_relevant_postings > 0 and (
            metrics.skill_extraction_coverage_pct < 80.0
            or not metrics.top_skills
            or top_skill_pct < 25.0
        )

        system_prompt = (
            "You are a senior talent market analyst for HireStack writing a concise, factual "
            "2-3 sentence executive summary for a hiring brief.\n"
            "Strict Rules:\n"
            "1. Use ONLY the exact numbers provided in the input metrics. NEVER change or invent counts, "
            "salaries, percentages, employers, or confidence labels.\n"
            "2. Describe salary_is_predicted=False as 'non-predicted salary' rather than assuming employer disclosure.\n"
            "3. Note that the hiring outlook reflects posting-side demand pressure, not candidate supply.\n"
            "4. When fewer than 3 comparable non-predicted observations exist, state "
            "'Insufficient comparable data (< 3 non-predicted observations)' and never headline a 1- or 2-posting salary figure.\n"
            "5. Mention major data limitations when relevant, including low skill counts caused by "
            "Adzuna snippet-length descriptions when applicable."
        )
        if corrective_error:
            system_prompt += f"\nPrevious output failed validation: {corrective_error}. Fix this strictly."

        comp_status_line = (
            "Compensation benchmark status: Insufficient comparable data (< 3 non-predicted observations)\n"
            if comp.valid_comparable_count < 3
            else ""
        )
        skill_note_line = (
            "Skill coverage note: Skill coverage and counts are limited because Adzuna provides snippet-length descriptions rather than full job descriptions.\n"
            if low_skill_signal
            else ""
        )
        human_prompt = (
            f"Role: {request.role}\n"
            f"Location: {request.location}\n"
            f"Total relevant postings: {metrics.demand.total_relevant_postings}\n"
            f"Unique employers: {metrics.demand.unique_employers_count}\n"
            f"Non-predicted salary rate: {comp.disclosure_rate_pct:.1f}% "
            f"({comp.valid_comparable_count} comparable {obs_word})\n"
            f"{comp_status_line}"
            f"Suggested job title: {recommendations.suggested_job_title}\n"
            f"Suggested salary band: {recommendations.suggested_salary_band}\n"
            f"Top skills: {', '.join(recommendations.recommended_skills) or 'None'}\n"
            f"{skill_note_line}"
            f"Hiring outlook: {metrics.hiring_outlook}\n"
            f"Limitations: {metrics.limitations}"
        )
        # BriefGenerator manages its own primary retry loop and explicit use_fallback=True call.
        return self._invoke_structured(
            schema=BriefNarrativeDraft,
            messages=[SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)],
            operation="brief_narrative_synthesis",
            use_fallback=use_fallback,
            allow_cross_provider_fallback=False,
        )

    def extract_jd_details(self, existing_jd: str) -> JDExtractionResult:
        """Extract explicitly mentioned skills and compensation statements from an existing JD."""
        system_prompt = (
            "You are a talent market analyst extracting explicitly mentioned skills and any "
            "genuine compensation/salary statement from an existing job description.\n"
            "Rules:\n"
            "1. Only extract skills explicitly present in the JD text.\n"
            "2. Set has_compensation_statement=true ONLY if a real pay/salary/CTC figure or range appears. "
            "Do NOT confuse years of experience, phone numbers, or job IDs with salary.\n"
            "3. Provide a concise 1-2 sentence jd_summary."
        )
        human_prompt = f"Existing Job Description:\n{existing_jd.strip()[:6000]}"
        return self._invoke_structured(
            schema=JDExtractionResult,
            messages=[SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)],
            operation="existing_jd_extraction",
        )


# Backward-compatible alias for existing imports/tests
GeminiLLMClient = UnifiedLLMClient


def create_llm_client(settings: Settings) -> ScoutLLMClient:
    """Create the configured runtime LLM client (lazy credential validation)."""
    return UnifiedLLMClient(settings=settings)
