"""Batch 6 unit tests for Dual LLM Provider Support (Google Gemini primary + Groq Cloud fallback)."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import SecretStr

from app.core.config import Settings
from app.core.exceptions import ConfigurationError, LLMServiceError
from app.core.logging import SecretRedactionFilter
from app.models.clarification import ClarityAssessment
from app.models.requests import HiringRequest
from app.services.llm.factory import (
    UnifiedLLMClient,
    classify_llm_error,
    create_llm_client,
    normalize_provider_name,
)


class _FakeStructuredRunner:
    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def invoke(self, messages: list[Any]) -> Any:
        return self._handler(messages)


class _FakeChatModel:
    """Minimal fake LangChain chat model supporting structured output and optional tool binding."""

    def __init__(
        self,
        *,
        structured_handler: Any = None,
        tool_handler: Any = None,
        supports_tools: bool = True,
        supports_structured: bool = True,
    ) -> None:
        self.structured_calls = 0
        self.tool_calls = 0
        self._structured_handler = structured_handler
        self._tool_handler = tool_handler
        self._supports_tools = supports_tools
        self._supports_structured = supports_structured
        self._disable_tools = not supports_tools

    def __getattribute__(self, name: str) -> Any:
        if name == "bind_tools" and object.__getattribute__(self, "_disable_tools"):
            raise AttributeError("Model does not support bind_tools")
        return object.__getattribute__(self, name)

    def with_structured_output(self, schema: Any) -> Any:
        if not self._supports_structured:
            raise RuntimeError("structured output is not supported by this model")

        def _run(messages: list[Any]) -> Any:
            self.structured_calls += 1
            return self._structured_handler(schema, messages)

        return _FakeStructuredRunner(_run)

    def bind_tools(self, tools: list[Any]) -> Any:
        def _run(messages: list[Any]) -> Any:
            self.tool_calls += 1
            return self._tool_handler(tools, messages)

        return _FakeStructuredRunner(_run)


def test_f_and_g_provider_normalization_and_missing_credential_validation() -> None:
    """Tests F & G: Gemini (google/gemini) and Groq provider factory validation."""
    assert normalize_provider_name("google") == "google"
    assert normalize_provider_name("gemini") == "google"
    assert normalize_provider_name("groq") == "groq"

    with pytest.raises(ConfigurationError):
        normalize_provider_name("unknown_provider")

    # Missing Gemini key raises ConfigurationError lazily on invoke
    s_gemini = Settings(_env_file=None, llm_provider="google", llm_model="gemini-test-model")
    client_g = create_llm_client(s_gemini)
    assert isinstance(client_g, UnifiedLLMClient)
    with pytest.raises(ConfigurationError) as exc_info:
        client_g.assess_clarity(HiringRequest(role="Data Analyst", location="Bangalore"), [])
    assert exc_info.value.details["missing_env_var"] == "GEMINI_API_KEY"

    # Missing Groq key raises ConfigurationError when Groq is primary
    s_groq = Settings(_env_file=None, llm_provider="groq", llm_model="llama-test-model")
    client_q = UnifiedLLMClient(settings=s_groq)
    with pytest.raises(ConfigurationError) as exc_info2:
        client_q.assess_clarity(HiringRequest(role="Data Analyst", location="Bangalore"), [])
    assert exc_info2.value.details["missing_env_var"] == "GROQ_API_KEY"


def test_h_primary_provider_selection_uses_gemini_without_calling_groq() -> None:
    """Test H: Healthy primary provider (Gemini) handles request; fallback (Groq) stays untouched."""
    settings = Settings(
        _env_file=None,
        llm_provider="google",
        llm_fallback_provider="groq",
        llm_model="gemini-test",
        llm_fallback_model="groq-test",
        gemini_api_key=SecretStr("gemini-secret"),
        groq_api_key=SecretStr("groq-secret"),
    )
    primary = _FakeChatModel(
        structured_handler=lambda schema, _msgs: ClarityAssessment(
            is_clear=True,
            reason="Specific role and city.",
            questions=[],
            missing_information=[],
        )
    )
    fallback = _FakeChatModel(
        structured_handler=lambda schema, _msgs: pytest.fail("Fallback should not be called")
    )
    client = UnifiedLLMClient(
        settings=settings,
        primary_model_override=primary,
        fallback_model_override=fallback,
    )
    res = client.assess_clarity(HiringRequest(role="Data Analyst", location="Bangalore"), [])
    assert res.is_clear is True
    assert primary.structured_calls == 1
    assert fallback.structured_calls == 0
    assert client.last_provider_used == "google"


def test_i_k_l_rate_limit_bounded_retry_and_cross_provider_groq_fallback() -> None:
    """Tests I, K, L: Rate-limit (429) triggers bounded primary retry, then cross-provider Groq fallback with Pydantic validation."""
    settings = Settings(
        _env_file=None,
        llm_provider="google",
        llm_fallback_provider="groq",
        llm_model="gemini-test",
        llm_fallback_model="groq-test",
        llm_primary_max_retries=1,
        gemini_api_key=SecretStr("gemini-secret"),
        groq_api_key=SecretStr("groq-secret"),
    )

    def _always_rate_limit(_schema: Any, _msgs: Any) -> Any:
        raise RuntimeError("HTTP 429 RESOURCE_EXHAUSTED: rate limit exceeded")

    primary = _FakeChatModel(structured_handler=_always_rate_limit)
    fallback = _FakeChatModel(
        structured_handler=lambda _schema, _msgs: {
            "is_clear": False,
            "reason": "Role is too broad.",
            "questions": ["Which engineering specialization?"],
            "missing_information": ["role_specialization"],
        }
    )
    client = UnifiedLLMClient(
        settings=settings,
        primary_model_override=primary,
        fallback_model_override=fallback,
    )
    res = client.assess_clarity(HiringRequest(role="Engineer", location="Texas"), [])
    assert isinstance(res, ClarityAssessment)
    assert res.is_clear is False
    # 1 initial attempt + 1 bounded retry = 2 primary calls, then 1 Groq fallback call
    assert primary.structured_calls == 2
    assert fallback.structured_calls == 1
    assert client.last_provider_used == "groq"
    assert client.last_fallback_reason == "primary_rate_limit"


def test_j_auth_failure_skips_redundant_primary_retry_and_falls_back_to_groq() -> None:
    """Test J: 401 auth failure on primary does not waste retries; immediately falls back to Groq."""
    assert classify_llm_error(RuntimeError("401 Unauthorized: API_KEY_INVALID")) == "auth"
    assert classify_llm_error(RuntimeError("429 Too Many Requests")) == "rate_limit"
    assert classify_llm_error(TimeoutError("Request timed out")) == "timeout"

    settings = Settings(
        _env_file=None,
        llm_provider="google",
        llm_fallback_provider="groq",
        llm_model="gemini-test",
        llm_fallback_model="groq-test",
        llm_primary_max_retries=3,
        gemini_api_key=SecretStr("bad-gemini-key"),
        groq_api_key=SecretStr("valid-groq-key"),
    )
    primary = _FakeChatModel(
        structured_handler=lambda _s, _m: (_ for _ in ()).throw(RuntimeError("401 Unauthorized: invalid api key"))
    )
    fallback = _FakeChatModel(
        structured_handler=lambda _s, _m: ClarityAssessment(
            is_clear=True, reason="Clear via Groq.", questions=[], missing_information=[]
        )
    )
    client = UnifiedLLMClient(
        settings=settings,
        primary_model_override=primary,
        fallback_model_override=fallback,
    )
    res = client.assess_clarity(HiringRequest(role="Data Analyst", location="Bangalore"), [])
    assert res.is_clear is True
    assert primary.structured_calls == 1  # No wasted retries on 401
    assert fallback.structured_calls == 1
    assert client.last_provider_used == "groq"
    assert client.last_fallback_reason == "primary_auth"


def test_m_tool_calling_capability_check_and_groq_fallback() -> None:
    """Test M: Tool calling falls back to Groq when supported, and reports capability error when unsupported."""
    settings = Settings(
        _env_file=None,
        llm_provider="google",
        llm_fallback_provider="groq",
        llm_model="gemini-test",
        llm_fallback_model="groq-test",
        llm_primary_max_retries=0,
        gemini_api_key=SecretStr("g-key"),
        groq_api_key=SecretStr("q-key"),
    )
    # Case 1: Primary fails transiently, Groq supports tool calling -> succeeds
    primary_fail = _FakeChatModel(
        tool_handler=lambda _t, _m: (_ for _ in ()).throw(RuntimeError("503 Service Unavailable"))
    )
    groq_ok = _FakeChatModel(
        tool_handler=lambda _t, _m: AIMessage(content="Calling search_jobs via Groq")
    )
    client = UnifiedLLMClient(
        settings=settings,
        primary_model_override=primary_fail,
        fallback_model_override=groq_ok,
    )
    msg = client.invoke_search_agent([HumanMessage(content="Search jobs")], tools=[])
    assert isinstance(msg, AIMessage)
    assert client.last_provider_used == "groq"

    # Case 2: Model lacks bind_tools capability -> clear LLMServiceError (no fabricated tool calls)
    no_tools_model = _FakeChatModel(supports_tools=False)
    client_no_tools = UnifiedLLMClient(
        settings=Settings(_env_file=None, llm_provider="google", llm_model="no-tools-model"),
        primary_model_override=no_tools_model,
    )
    with pytest.raises(LLMServiceError) as exc_info:
        client_no_tools.invoke_search_agent([HumanMessage(content="Search jobs")], tools=[])
    assert "capability" in str(exc_info.value).lower()
    assert exc_info.value.details.get("error_category") == "capability"

    # Case 3 (T017): Capability error on primary activates Groq fallback when configured
    fallback_tool_ok = _FakeChatModel(
        tool_handler=lambda _t, _m: AIMessage(content="Recovered via Groq tool call"),
        structured_handler=lambda _s, _m: ClarityAssessment(
            is_clear=True, reason="Groq structured recovery.", questions=[], missing_information=[]
        ),
    )
    no_struct_primary = _FakeChatModel(supports_tools=False, supports_structured=False)
    client_fb = UnifiedLLMClient(
        settings=settings,
        primary_model_override=no_struct_primary,
        fallback_model_override=fallback_tool_ok,
    )
    msg_fb = client_fb.invoke_search_agent([HumanMessage(content="Search jobs")], tools=[])
    assert isinstance(msg_fb, AIMessage)
    assert client_fb.last_provider_used == "groq"
    assert client_fb.last_fallback_reason == "primary_capability"

    clarity_fb = client_fb.assess_clarity(HiringRequest(role="Data Analyst", location="Bangalore"), [])
    assert clarity_fb.is_clear is True
    assert client_fb.last_provider_used == "groq"
    assert client_fb.last_fallback_reason == "primary_capability"


def test_groq_bind_tools_schema_compatibility_and_tool_node_fallback() -> None:
    """Verify ChatGroq bind_tools schema avoids nullable anyOf/country and executes fallback tool calls."""
    import json

    from langchain_groq import ChatGroq

    from app.tools.job_search_tool import create_search_jobs_tool
    from tests.fixtures.fake_jobs_client import FakeJobsAPIClient

    fake_jobs = FakeJobsAPIClient(default_count_per_query=2)
    tool = create_search_jobs_tool(fake_jobs, default_country="gb")

    # Inspect actual Groq-bound tool schema without making network calls
    groq_llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key="gsk-offline-test")
    bound_groq = groq_llm.bind_tools([tool])
    groq_tools = bound_groq.kwargs["tools"]
    assert len(groq_tools) == 1
    params = groq_tools[0]["function"]["parameters"]
    assert "country" not in params["properties"]
    assert set(params["properties"].keys()) == {"query", "location", "date_range_days", "max_results"}
    for prop_schema in params["properties"].values():
        assert "anyOf" not in prop_schema

    # Simulate Gemini 401 -> Groq tool call without 'country' -> tool execution
    settings = Settings(
        _env_file=None,
        llm_provider="google",
        llm_fallback_provider="groq",
        llm_model="gemini-test",
        llm_fallback_model="llama-3.3-70b-versatile",
        gemini_api_key=SecretStr("bad-gem"),
        groq_api_key=SecretStr("valid-groq"),
    )
    primary_auth_fail = _FakeChatModel(
        tool_handler=lambda _t, _m: (_ for _ in ()).throw(RuntimeError("401 Unauthorized"))
    )
    groq_tool_call = _FakeChatModel(
        tool_handler=lambda _t, _m: AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_jobs",
                    "args": {
                        "query": "Data Analyst",
                        "location": "Bangalore",
                        "date_range_days": 30,
                        "max_results": 20,
                    },
                    "id": "call_groq_1",
                }
            ],
        )
    )
    client = UnifiedLLMClient(
        settings=settings,
        primary_model_override=primary_auth_fail,
        fallback_model_override=groq_tool_call,
    )
    ai_msg = client.invoke_search_agent([HumanMessage(content="Search jobs")], tools=[tool])
    assert client.last_provider_used == "groq"
    assert client.last_fallback_reason == "primary_auth"

    payload = json.loads(tool.invoke(ai_msg.tool_calls[0]["args"]))
    assert payload["status"] == "succeeded"
    assert payload["country"] == "in"
    assert len(payload["postings"]) == 2


def test_n_no_api_key_leakage_for_gemini_or_groq() -> None:
    """Test N: Gemini and Groq keys never appear in safe summaries or redacted logs."""
    gem_secret = "AIzaSy-FAKE-GEMINI-SECRET-99999"
    groq_secret = "gsk_FAKE_GROQ_SECRET_88888"
    settings = Settings(
        _env_file=None,
        llm_provider="google",
        llm_fallback_provider="groq",
        gemini_api_key=SecretStr(gem_secret),
        groq_api_key=SecretStr(groq_secret),
    )
    summary = settings.get_safe_summary()
    summary_text = str(summary)
    assert gem_secret not in summary_text
    assert groq_secret not in summary_text
    assert summary["gemini_key_configured"] is True
    assert summary["groq_key_configured"] is True

    redactor = SecretRedactionFilter(settings.configured_secret_values())
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=f"Attempted call with {gem_secret} and {groq_secret}",
        args=(),
        exc_info=None,
    )
    redactor.filter(record)
    assert gem_secret not in record.getMessage()
    assert groq_secret not in record.getMessage()
    assert "[REDACTED]" in record.getMessage()
