"""LangChain @tool definitions bound to the search agent."""

from app.tools.job_search_tool import SearchJobsInput, create_search_jobs_tool

__all__ = ["SearchJobsInput", "create_search_jobs_tool"]
