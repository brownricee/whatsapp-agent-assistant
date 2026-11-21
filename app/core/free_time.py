"""Free-slot math, so the LLM never works out free time itself.

Pure functions: busy intervals go in, free slots come out, clipped to a daily window of local
hours. The window is wall-clock time in the user's timezone, so it holds across DST changes (on a
fall-back day the 8-22 window is still 08:00 to 22:00 on the wall, one real hour longer).
"""

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from app.core.dates import add_duration


@dataclass(frozen=True)
class Interval:
    """A half-open span of aware datetimes."""

    start: datetime
    end: datetime


def daily_windows(
    start: datetime, end: datetime, *, tz: ZoneInfo, earliest_hour: int, latest_hour: int
) -> list[Interval]:
    """The ``earliest_hour``-``latest_hour`` window of each local day, clipped to ``[start, end)``.

    ``latest_hour`` may be 24 (midnight at the end of the day). Empty windows are left out.
    """
    first_day = start.astimezone(tz).date()
    windows: list[Interval] = []
    day = datetime.combine(first_day, time(0), tzinfo=tz)
    while day < end:
        opens = add_duration(day, timedelta(hours=earliest_hour))
        closes = add_duration(day, timedelta(hours=latest_hour))
        clipped = Interval(max(opens, start), min(closes, end))
        if clipped.start < clipped.end:
            windows.append(clipped)
        day = add_duration(day, timedelta(days=1))
    return windows


def _merge(busy: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for interval in sorted(busy, key=lambda i: i.start):
        if merged and interval.start <= merged[-1].end:
            merged[-1] = Interval(merged[-1].start, max(merged[-1].end, interval.end))
        else:
            merged.append(interval)
    return merged


def free_slots(
    busy: list[Interval],
    start: datetime,
    end: datetime,
    *,
    tz: ZoneInfo,
    min_duration: timedelta,
    earliest_hour: int,
    latest_hour: int,
) -> list[Interval]:
    """Free spans of at least ``min_duration`` inside the daily hour windows of ``[start, end)``,
    in time order. Busy intervals may overlap, touch or arrive unsorted."""
    merged = _merge(busy)
    slots: list[Interval] = []
    for window in daily_windows(
        start, end, tz=tz, earliest_hour=earliest_hour, latest_hour=latest_hour
    ):
        cursor = window.start
        for interval in merged:
            if interval.end <= cursor:
                continue
            if interval.start >= window.end:
                break
            if interval.start - cursor >= min_duration:
                slots.append(Interval(cursor, interval.start))
            cursor = max(cursor, interval.end)
        if window.end - cursor >= min_duration:
            slots.append(Interval(cursor, window.end))
    return slots
