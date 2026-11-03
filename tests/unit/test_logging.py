import json
import logging

import pytest

from app.core.logging import configure_logging


def _last_line(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert lines, "expected a log line on stdout"
    parsed = json.loads(lines[-1])
    assert isinstance(parsed, dict)
    return parsed


def test_info_log_is_one_json_line_with_structured_fields(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("INFO")

    logging.getLogger("app.test").info(
        "webhook_request",
        extra={"message_id": "wamid.1", "user_id": "u1", "duplicate": False, "latency_ms": 12},
    )

    line = _last_line(capsys)
    assert line["level"] == "info"
    assert line["event"] == "webhook_request"
    assert line["logger"] == "app.test"
    assert line["message_id"] == "wamid.1"
    assert line["user_id"] == "u1"
    assert line["duplicate"] is False
    assert line["latency_ms"] == 12
    assert "timestamp" in line


def test_info_log_redacts_message_bodies_and_tokens(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("INFO")

    logging.getLogger("app.test").info(
        "inbound",
        extra={
            "body": "my private message about the dentist",
            "access_token": "ya29.secret-access",
            "refresh_token": "1//secret-refresh",
            "message_id": "wamid.2",
        },
    )

    raw = capsys.readouterr().out
    assert "dentist" not in raw
    assert "secret-access" not in raw
    assert "secret-refresh" not in raw
    assert "wamid.2" in raw


def test_tokens_are_redacted_even_at_debug_level(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("DEBUG")

    logging.getLogger("app.test").debug(
        "debugging", extra={"access_token": "ya29.secret-access", "body": "hello there"}
    )

    raw = capsys.readouterr().out
    assert "secret-access" not in raw
    assert "hello there" in raw  # bodies are only allowed below info level


def test_configure_logging_is_idempotent(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    configure_logging("INFO")

    logging.getLogger("app.test").info("once")

    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 1


def test_info_log_redacts_nested_bodies_and_tokens(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("INFO")

    logging.getLogger("app.test").info(
        "inbound",
        extra={
            "payload": {
                "message_id": "wamid.3",
                "body": "nested private words",
                "auth": {"access_token": "ya29.nested-secret"},
            },
            "events": [{"text": "listed private words", "refresh_token": "1//listed-secret"}],
        },
    )

    raw = capsys.readouterr().out
    assert "private words" not in raw
    assert "nested-secret" not in raw
    assert "listed-secret" not in raw
    assert "wamid.3" in raw
