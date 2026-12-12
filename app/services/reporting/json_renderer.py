"""Deterministic JSON serializer and parser for validated MarketBrief models."""

from __future__ import annotations

from app.models.market_brief import MarketBrief


def render_brief_json(brief: MarketBrief) -> str:
    """Serialize a validated MarketBrief directly to formatted JSON preserving nulls and enums."""
    return brief.model_dump_json(indent=2)


def parse_brief_json(raw_json: str) -> MarketBrief:
    """Round-trip validate JSON back into a MarketBrief Pydantic model."""
    return MarketBrief.model_validate_json(raw_json)
