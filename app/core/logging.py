"""Structured JSON logging with redaction.

One JSON object per line on stdout. Fields passed via ``extra=`` become top-level keys.
Two kinds of values are never written at info level or above:

- tokens and secrets (any key containing ``token``, ``secret``, ``password``, ...), at any level
- message bodies (``body``, ``text``, ...), because they are the user's private content

Redaction is by key and recurses into dicts and lists passed via ``extra=``. It cannot see inside
free text: never interpolate a body or token into the log message itself, and note that exception
text is written as-is. Pass such values as keyed ``extra`` fields instead.
"""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

REDACTED = "[redacted]"

# Keys containing any of these substrings are secrets: redacted at every level.
_SECRET_KEY_PARTS = ("token", "secret", "password", "authorization", "api_key", "credential")
# Exact keys holding user content: redacted at info level and above, allowed when debugging.
_BODY_KEYS = frozenset({"body", "text", "message_body", "content", "caption"})

_STANDARD_ATTRS = frozenset(
    {
        *logging.LogRecord("", 0, "", 0, "", (), None).__dict__,
        "message",
        "asctime",
        "taskName",
    }
)
_HANDLER_MARK = "_course_assistant_handler"


def _redact(key: str, value: Any, levelno: int) -> Any:
    """Redact by key, recursing into dicts and lists so nested payloads are covered too."""
    lowered = key.lower()
    if any(part in lowered for part in _SECRET_KEY_PARTS):
        return REDACTED
    if lowered in _BODY_KEYS and levelno >= logging.INFO:
        return REDACTED
    if isinstance(value, dict):
        return {str(k): _redact(str(k), v, levelno) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_redact(key, item, levelno) for item in value]
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS:
                payload[key] = _redact(key, value, record.levelno)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Install the JSON handler on the root logger. Safe to call more than once."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    setattr(handler, _HANDLER_MARK, True)
    root.addHandler(handler)
    root.setLevel(level.upper())

    # These log full request URLs, which can carry OAuth codes and link tokens; the Anthropic SDK
    # logs whole request bodies (the user's message and the system prompt) when debugging.
    for noisy in ("httpx", "httpcore", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
