"""LangGraph Store-backed long-term user preference service (Official Stretch Goal S01).

Uses LangGraph's genuine ``InMemoryStore`` (``langgraph.store.memory.InMemoryStore``)
because ``langgraph.store.sqlite`` is not installed in this environment. Preferences
persist across separate research runs (separate ``thread_id``s) within the application
process lifetime. This process-local scope is explicitly documented and never misrepresented
as durable cross-restart disk storage.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

logger = logging.getLogger("talent_market_scout.services.memory")

DEFAULT_USER_ID = "default_user"
PREFERENCE_KEY = "user_preferences"
ALLOWED_PREFERENCE_KEYS = frozenset(
    {"preferred_currency", "preferred_work_mode", "reporting_preferences"}
)
FORBIDDEN_KEY_SUBSTRINGS = (
    "api_key",
    "secret",
    "token",
    "password",
    "credential",
    "existing_jd",
    "job_description",
)


def create_preference_store() -> InMemoryStore:
    """Create a genuine LangGraph ``InMemoryStore`` instance."""
    return InMemoryStore()


def _namespace(user_id: str = DEFAULT_USER_ID) -> tuple[str, str, str]:
    clean_user = (user_id or DEFAULT_USER_ID).strip() or DEFAULT_USER_ID
    return ("hirestack", "preferences", clean_user)


def get_user_preferences(
    store: Optional[BaseStore],
    user_id: str = DEFAULT_USER_ID,
) -> dict[str, Any]:
    """Retrieve safe stored preferences for ``user_id`` from LangGraph Store."""
    if store is None:
        return {}
    item = store.get(_namespace(user_id), PREFERENCE_KEY)
    if item is None or not isinstance(item.value, dict):
        return {}
    return {k: v for k, v in item.value.items() if k in ALLOWED_PREFERENCE_KEYS and v is not None}


def save_user_preferences(
    store: Optional[BaseStore],
    updates: dict[str, Any],
    user_id: str = DEFAULT_USER_ID,
) -> dict[str, Any]:
    """Persist only allowlisted, non-sensitive preferences into LangGraph Store.

    Explicitly rejects API credentials, secrets, or raw private job descriptions.
    """
    if store is None:
        return {}

    for raw_key in updates:
        lower_key = str(raw_key).lower()
        if any(bad in lower_key for bad in FORBIDDEN_KEY_SUBSTRINGS):
            raise ValueError(
                f"Refusing to store sensitive or private field '{raw_key}' in LangGraph Store."
            )

    current = get_user_preferences(store, user_id=user_id)
    merged = dict(current)

    if "preferred_currency" in updates and updates["preferred_currency"]:
        currency = str(updates["preferred_currency"]).strip().upper()
        if len(currency) == 3 and currency.isalpha():
            merged["preferred_currency"] = currency

    if "preferred_work_mode" in updates and updates["preferred_work_mode"]:
        mode = str(updates["preferred_work_mode"]).strip()
        if mode:
            merged["preferred_work_mode"] = mode

    if "reporting_preferences" in updates and isinstance(updates["reporting_preferences"], dict):
        merged["reporting_preferences"] = {
            str(k): str(v)
            for k, v in updates["reporting_preferences"].items()
            if not any(bad in str(k).lower() for bad in FORBIDDEN_KEY_SUBSTRINGS)
        }

    if merged != current:
        payload = {
            **merged,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        store.put(_namespace(user_id), PREFERENCE_KEY, payload)
        logger.info(
            "Updated LangGraph Store preferences for user='%s': keys=%s",
            user_id,
            sorted(k for k in merged if k in ALLOWED_PREFERENCE_KEYS),
        )

    return merged


def resolve_effective_currency(
    *,
    explicit_currency: Optional[str],
    store: Optional[BaseStore],
    user_id: str = DEFAULT_USER_ID,
) -> tuple[Optional[str], bool]:
    """Resolve the reporting currency for a run and update Store on explicit choice.

    Returns ``(effective_currency, loaded_from_store)``:
    - If ``explicit_currency`` is provided, it overrides any stored value and updates Store.
    - If ``explicit_currency`` is None/blank, falls back to Store's ``preferred_currency``.
    - Never overwrites an explicit user preference with an automatically inferred value.
    """
    if explicit_currency and explicit_currency.strip():
        clean = explicit_currency.strip().upper()
        save_user_preferences(store, {"preferred_currency": clean}, user_id=user_id)
        return clean, False

    prefs = get_user_preferences(store, user_id=user_id)
    stored = prefs.get("preferred_currency")
    if isinstance(stored, str) and stored.strip():
        return stored.strip().upper(), True
    return None, False
