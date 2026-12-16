"""Timezone-aware date resolution, so the LLM never does date math.

Pure functions: callers pass "now" and the user's timezone. Everything is wall-clock in that
timezone; results are aware datetimes in it.
"""

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from dateparser.date import DateDataParser

_WEEKDAYS = (
    "monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tues?|wed|thur?s?|fri|sat|sun"
)
# "Thursday 7pm", "on Friday at 9:30am", "Wednesday": a weekday with at most a clock time.
_WEEKDAY_WITH_TIME = re.compile(
    rf"^(?:on\s+)?(?:{_WEEKDAYS})\.?(?:\s+(?:at\s+)?\d{{1,2}}(?::\d\d)?\s*(?:am|pm)?)?$",
    re.IGNORECASE,
)


_PARTS_OF_DAY = {"morning": (8, 12), "afternoon": (12, 17), "evening": (17, 22)}
_PART_OF_DAY = re.compile(rf"\s*\b({'|'.join(_PARTS_OF_DAY)})\b\s*", re.IGNORECASE)


@dataclass(frozen=True)
class DateRange:
    """A half-open range: ``start`` is included, ``end`` is not."""

    start: datetime
    end: datetime


class DateResolutionError(ValueError):
    """The text could not be turned into a date. Later tools ask the user to clarify."""


def localize(wall: datetime, tz: ZoneInfo) -> datetime:
    """Attach ``tz`` to a naive wall-clock time.

    A time inside a spring-forward gap moves forward to the first valid time. An ambiguous
    fall-back time takes its first occurrence.
    """
    wall = wall.replace(tzinfo=None)
    candidate = wall.replace(tzinfo=tz, fold=0)
    while candidate.astimezone(UTC).astimezone(tz).replace(tzinfo=None) != wall:
        wall += timedelta(minutes=1)
        candidate = wall.replace(tzinfo=tz, fold=0)
    return candidate


def add_duration(start: datetime, delta: timedelta) -> datetime:
    """Add a duration as wall-clock time, so one hour after 1pm is 2pm across a DST change."""
    tz = start.tzinfo
    if not isinstance(tz, ZoneInfo):
        raise TypeError("start must carry a ZoneInfo timezone")
    return localize(start.replace(tzinfo=None) + delta, tz)


@dataclass(frozen=True)
class Moment:
    """A resolved point in time. ``day_only``: the text named a day but no time of day, so ``at``
    is midnight that day."""

    at: datetime
    day_only: bool


def resolve_datetime(text: str, *, now: datetime, tz: ZoneInfo) -> datetime:
    """Resolve an ISO 8601 local datetime (no offset) or a phrase to one aware datetime.

    A phrase with no time of day ("tomorrow", "Oct 30") resolves to midnight that day.
    """
    return resolve_moment(text, now=now, tz=tz).at


def resolve_moment(text: str, *, now: datetime, tz: ZoneInfo) -> Moment:
    """``resolve_datetime``, also saying whether the text gave a time of day or only a day."""
    cleaned = text.strip()
    try:
        day = date.fromisoformat(cleaned)
    except ValueError:
        pass
    else:
        return Moment(localize(datetime.combine(day, datetime.min.time()), tz), day_only=True)
    try:
        iso = datetime.fromisoformat(cleaned)
    except ValueError:
        pass
    else:
        if iso.tzinfo is not None:
            raise DateResolutionError(f"expected a local time without an offset: {text!r}")
        return Moment(localize(iso, tz), day_only=False)

    local_now = now.astimezone(tz).replace(tzinfo=None)
    parser = DateDataParser(
        settings={
            "RELATIVE_BASE": local_now,
            "PREFER_DATES_FROM": "future",
            "RETURN_TIME_AS_PERIOD": True,
        }
    )
    data = parser.get_date_data(cleaned)
    if data.date_obj is None:
        raise DateResolutionError(f"could not understand {text!r} as a date or time")
    wall = data.date_obj.replace(tzinfo=None)
    day_only = data.period != "time"
    if day_only:
        wall = wall.replace(hour=0, minute=0, second=0, microsecond=0)
    elif _WEEKDAY_WITH_TIME.match(cleaned) and wall - timedelta(days=7) > local_now:
        # dateparser always jumps a week ahead for today's weekday; today still counts if the
        # requested time has not passed.
        wall -= timedelta(days=7)
    return Moment(localize(wall, tz), day_only)


@dataclass(frozen=True)
class RelativeDay:
    """A day given as a week of the term and a weekday ("Week 6, Thursday"): ``weekday`` 0 is
    Monday. It becomes a date once the term start is known (``Term.day``)."""

    week: int
    weekday: int


@dataclass(frozen=True)
class Term:
    """A Course's term: ``start`` is its first day of classes, ``end`` (when known) its last day,
    finals included. Both days are inside the term.

    A Syllabus's relative dates ("Week 6, Thursday") count weeks from the Monday-to-Sunday week
    holding ``start``: that is Week 1, even when classes begin mid-week.
    """

    start: date
    end: date | None = None

    def day(self, *, week: int, weekday: int) -> date:
        """The day of ``weekday`` (0 = Monday) in Week ``week`` of this term."""
        monday = self.start - timedelta(days=self.start.weekday())
        return monday + timedelta(weeks=week - 1, days=weekday)

    def due(self, *, week: int, weekday: int, at: time, tz: ZoneInfo) -> datetime:
        """``day`` at the wall-clock time ``at`` in ``tz`` (see ``localize`` for DST changes)."""
        return localize(datetime.combine(self.day(week=week, weekday=weekday), at), tz)

    def contains(self, day: date) -> bool:
        """Whether ``day`` falls in the term; with no known end, any day from the start does."""
        return self.start <= day and (self.end is None or day <= self.end)


def _midnight(day: datetime, tz: ZoneInfo) -> datetime:
    return localize(day.replace(hour=0, minute=0, second=0, microsecond=0), tz)


def _days(start: datetime, count: int) -> DateRange:
    return DateRange(start, add_duration(start, timedelta(days=count)))


def resolve_range(text: str, *, now: datetime, tz: ZoneInfo) -> DateRange:
    """Resolve a phrase naming a span to a half-open range in ``tz``.

    Weeks run Monday to Sunday and weekends Saturday to Sunday. A day or date alone is the whole
    day; "morning" is 8-12, "afternoon" 12-17 and "evening" 17-22 on that day.
    """
    local_now = now.astimezone(tz).replace(tzinfo=None)
    today = _midnight(local_now, tz)
    monday = today - timedelta(days=today.weekday())
    named = {
        "today": lambda: _days(today, 1),
        "tomorrow": lambda: _days(add_duration(today, timedelta(days=1)), 1),
        "this week": lambda: _days(monday, 7),
        "next week": lambda: _days(add_duration(monday, timedelta(days=7)), 7),
        "this weekend": lambda: _days(add_duration(monday, timedelta(days=5)), 2),
        "next weekend": lambda: _days(add_duration(monday, timedelta(days=12)), 2),
    }
    cleaned = " ".join(text.lower().split())
    if cleaned in named:
        return named[cleaned]()

    part = _PART_OF_DAY.search(cleaned)
    day_text = _PART_OF_DAY.sub(" ", cleaned).strip() if part else cleaned
    if day_text in named:
        day = named[day_text]().start
    else:
        day = resolve_datetime(day_text, now=now, tz=tz)
    if part is None:
        return _days(day, 1)
    start_hour, end_hour = _PARTS_OF_DAY[part.group(1)]
    base = day.replace(tzinfo=None, hour=0)
    return DateRange(
        localize(base.replace(hour=start_hour), tz), localize(base.replace(hour=end_hour), tz)
    )
