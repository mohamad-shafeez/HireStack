"""Shared Adzuna supported-country definitions and deterministic alias normalization."""

from __future__ import annotations

import re
from typing import Optional

# Subset of officially documented Adzuna country endpoints (ISO alpha-2)
SUPPORTED_ADZUNA_COUNTRIES: frozenset[str] = frozenset(
    {
        "at",
        "au",
        "be",
        "br",
        "ca",
        "ch",
        "de",
        "es",
        "fr",
        "gb",
        "in",
        "it",
        "mx",
        "nl",
        "nz",
        "pl",
        "sg",
        "us",
        "za",
    }
)

# Canonical country names and common English/local aliases -> Adzuna 2-letter code
COUNTRY_ALIASES: dict[str, str] = {
    "austria": "at",
    "österreich": "at",
    "osterreich": "at",
    "australia": "au",
    "belgium": "be",
    "belgique": "be",
    "belgië": "be",
    "belgie": "be",
    "brazil": "br",
    "brasil": "br",
    "canada": "ca",
    "switzerland": "ch",
    "schweiz": "ch",
    "suisse": "ch",
    "svizzera": "ch",
    "germany": "de",
    "deutschland": "de",
    "spain": "es",
    "españa": "es",
    "espana": "es",
    "france": "fr",
    "uk": "gb",
    "u k": "gb",
    "united kingdom": "gb",
    "great britain": "gb",
    "britain": "gb",
    "england": "gb",
    "scotland": "gb",
    "wales": "gb",
    "india": "in",
    "bharat": "in",
    "italy": "it",
    "italia": "it",
    "mexico": "mx",
    "méxico": "mx",
    "netherlands": "nl",
    "the netherlands": "nl",
    "holland": "nl",
    "nederland": "nl",
    "new zealand": "nz",
    "poland": "pl",
    "polska": "pl",
    "singapore": "sg",
    "us": "us",
    "usa": "us",
    "u s": "us",
    "u s a": "us",
    "united states": "us",
    "united states of america": "us",
    "america": "us",
    "south africa": "za",
}

_CLEAN_SEP_RE = re.compile(r"[._,-]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_adzuna_country_code(raw_country: Optional[str]) -> Optional[str]:
    """Normalize a 2-letter Adzuna code or country name/alias into a valid code, or None."""
    if not isinstance(raw_country, str):
        return None
    stripped = raw_country.strip().lower()
    if not stripped:
        return None
    if stripped in SUPPORTED_ADZUNA_COUNTRIES:
        return stripped
    cleaned = _MULTI_SPACE_RE.sub(" ", _CLEAN_SEP_RE.sub(" ", stripped)).strip()
    if cleaned in SUPPORTED_ADZUNA_COUNTRIES:
        return cleaned
    return COUNTRY_ALIASES.get(cleaned)
