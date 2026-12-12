"""Centralized logging configuration with automatic secret redaction."""

from __future__ import annotations

import logging
import re
from typing import Iterable

REDACTED_PLACEHOLDER = "[REDACTED]"

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|app[_-]?key|app[_-]?id|secret|token|password)\s*([=:])\s*([^\s,;\"']+)"
)


class SecretRedactionFilter(logging.Filter):
    """Logging filter that masks known secret values and key-value credential patterns."""

    def __init__(self, secrets: Iterable[str] | None = None) -> None:
        super().__init__()
        self._secrets = [s for s in (secrets or []) if s]

    def _redact(self, text: str) -> str:
        redacted = text
        for secret in self._secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, REDACTED_PLACEHOLDER)
        redacted = _SENSITIVE_KEY_PATTERN.sub(
            rf"\1\2{REDACTED_PLACEHOLDER}",
            redacted,
        )
        return redacted

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._redact(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    self._redact(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: self._redact(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def setup_logging(
    log_level: str = "INFO",
    secrets: Iterable[str] | None = None,
) -> logging.Logger:
    """Configure root logging format, level, and secret redaction."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    redaction_filter = SecretRedactionFilter(secrets=secrets)

    if not root_logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(level)
        handler.setFormatter(formatter)
        handler.addFilter(redaction_filter)
        root_logger.addHandler(handler)
    else:
        for handler in root_logger.handlers:
            handler.setLevel(level)
            handler.setFormatter(formatter)
            # Replace prior SecretRedactionFilter instances to avoid duplicates
            handler.filters = [
                f for f in handler.filters if not isinstance(f, SecretRedactionFilter)
            ]
            handler.addFilter(redaction_filter)

    return logging.getLogger("talent_market_scout")
