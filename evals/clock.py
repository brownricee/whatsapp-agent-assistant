"""The evals' frozen clock: Tue Oct 20 2026, 10:00 America/Chicago, so "Thursday 7pm" has one
correct answer."""

from datetime import datetime
from zoneinfo import ZoneInfo

EVAL_TZ = ZoneInfo("America/Chicago")
FROZEN_NOW = datetime(2026, 10, 20, 10, 0, tzinfo=EVAL_TZ)
