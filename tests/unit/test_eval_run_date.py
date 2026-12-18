"""The tool-call eval stamps its results with the day in ``DEFAULT_TIMEZONE``, not the
container's UTC day (#69)."""

from datetime import UTC, date, datetime

import pytest

from app.core.config import get_settings
from evals.tool_calls.__main__ import run_date


def test_a_chicago_evening_run_is_stamped_with_the_chicago_day() -> None:
    # 9pm CST on Dec 18 is already Dec 19 in UTC.
    assert run_date(datetime(2026, 12, 19, 3, 0, tzinfo=UTC)) == date(2026, 12, 18)


def test_the_day_follows_default_timezone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_TIMEZONE", "Asia/Tokyo")
    get_settings.cache_clear()
    # 4pm UTC on Dec 18 is already Dec 19 in Tokyo.
    assert run_date(datetime(2026, 12, 18, 16, 0, tzinfo=UTC)) == date(2026, 12, 19)
