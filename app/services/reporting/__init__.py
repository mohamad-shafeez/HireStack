"""Reporting services: MarketBrief synthesis, validation, JSON/Markdown rendering, and Feature B."""

from app.services.reporting.brief_generator import generate_validated_market_brief
from app.services.reporting.jd_audit import (
    audit_existing_job_description,
    build_job_description_output,
    generate_job_ad_lead,
)
from app.services.reporting.json_renderer import parse_brief_json, render_brief_json
from app.services.reporting.markdown_renderer import render_brief_markdown
from app.services.reporting.recommendations import build_hiring_recommendations
from app.services.reporting.validation import validate_market_brief

__all__ = [
    "audit_existing_job_description",
    "build_hiring_recommendations",
    "build_job_description_output",
    "generate_job_ad_lead",
    "generate_validated_market_brief",
    "parse_brief_json",
    "render_brief_json",
    "render_brief_markdown",
    "validate_market_brief",
]
