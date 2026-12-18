"""UserCalendar: the user's primary Google Calendar as the tools see it.

A real ``CalendarClient`` talks to the respx-backed ``FakeCalendar``; only the token source is a
stand-in. Times are November 2026 in Chicago (CST, UTC-6) unless a test says otherwise.
"""

from collections.abc import AsyncIterator
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
import respx

from app.core.config import get_settings
from app.core.dates import DateRange
from app.integrations.google_calendar import CalendarClient
from app.user_calendar import UserCalendar, zone_or_default
from tests.fakes import FakeCalendar
from tests.support import GOOGLE_ACCESS_TOKEN

CHICAGO = ZoneInfo("America/Chicago")
LONDON = ZoneInfo("Europe/London")


def at(day: int, hour: int, minute: int = 0, tz: ZoneInfo = CHICAGO) -> datetime:
    return datetime(2026, 11, day, hour, minute, tzinfo=tz)


class StaticToken:
    async def access_token(self) -> str | None:
        return GOOGLE_ACCESS_TOKEN

    async def refresh(self) -> str:
        return GOOGLE_ACCESS_TOKEN


@pytest.fixture
async def http() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as client:
        yield client


@pytest.fixture
def google() -> Any:
    with respx.mock(assert_all_called=False) as mock:
        yield mock


@pytest.fixture
def calendar(google: Any) -> FakeCalendar:
    return FakeCalendar(google, GOOGLE_ACCESS_TOKEN)


async def _open(http: httpx.AsyncClient, fallback: ZoneInfo = LONDON) -> UserCalendar:
    return await UserCalendar.open(CalendarClient(http, StaticToken()), fallback=fallback)


async def test_opening_settles_on_the_primary_calendars_timezone(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    calendar.time_zone = "America/New_York"

    user_calendar = await _open(http)

    assert user_calendar.tz == ZoneInfo("America/New_York")


async def test_whitespace_around_the_zone_google_gives_is_ignored(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    calendar.time_zone = " America/New_York\n"

    assert (await _open(http, fallback=LONDON)).tz == ZoneInfo("America/New_York")


@pytest.mark.parametrize("unusable", ["Mars/Olympus", ""])
async def test_a_zone_google_gives_that_is_not_a_usable_iana_name_means_the_fallback(
    unusable: str, http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    calendar.time_zone = unusable

    assert (await _open(http, fallback=LONDON)).tz == LONDON


async def test_when_google_cannot_be_reached_the_fallback_is_used(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    calendar.fail_with = 503

    assert (await _open(http, fallback=LONDON)).tz == LONDON


async def test_events_come_back_in_the_user_timezone_sorted_with_all_day_first_on_a_day(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    utc = ZoneInfo("UTC")
    calendar.add_event("late", "Coffee", at(20, 21, tz=utc), at(20, 22, tz=utc))  # 3-4pm CST
    calendar.add_event("early", "Lecture", at(20, 15, tz=utc), at(20, 16, tz=utc))  # 9-10am
    calendar.add_all_day("bday", "Alex's birthday", date(2026, 11, 20))
    calendar.add_event("prev", "Late night", at(19, 23), at(20, 0, 30))  # starts the day before
    user_calendar = await _open(http, fallback=CHICAGO)

    found = await user_calendar.events(DateRange(at(20, 0), at(21, 0)))

    assert [(e.title, e.start, e.end, e.all_day) for e in found.events] == [
        ("Late night", at(19, 23), at(20, 0, 30), False),
        ("Alex's birthday", at(20, 0), at(21, 0), True),  # midnight to midnight, end exclusive
        ("Lecture", at(20, 9), at(20, 10), False),
        ("Coffee", at(20, 15), at(20, 16), False),
    ]
    assert all(e.start.tzinfo == CHICAGO and e.end.tzinfo == CHICAGO for e in found.events)
    assert found.truncated is False


async def test_events_include_free_marked_and_declined_ones_and_flag_bot_created_events(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    calendar.add_event("fyi", "Office hours", at(20, 9), at(20, 10), transparent=True)
    calendar.add_event("no", "Optional sync", at(20, 11), at(20, 12), declined=True)
    calendar.add_event("bot", "Study", at(20, 13), at(20, 14), bot_created=True)
    user_calendar = await _open(http, fallback=CHICAGO)

    found = await user_calendar.events(DateRange(at(20, 0), at(21, 0)))

    assert [(e.title, e.bot_created) for e in found.events] == [
        ("Office hours", False),
        ("Optional sync", False),
        ("Study", True),
    ]


async def test_a_query_keeps_only_the_matching_events(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    calendar.add_event("d", "Dentist", at(24, 14), at(24, 15))
    calendar.add_event("l", "Lunch", at(24, 12), at(24, 13))
    user_calendar = await _open(http, fallback=CHICAGO)

    found = await user_calendar.events(DateRange(at(20, 0), at(30, 0)), query="dentist")

    assert [e.title for e in found.events] == ["Dentist"]
    assert calendar.queries == ["dentist"]


async def test_conflicts_are_the_busy_events_overlapping_the_range(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    calendar.add_all_day("conf", "Conference", date(2026, 11, 19))
    calendar.add_all_day("reading", "Reading day", date(2026, 11, 19), transparent=True)
    calendar.add_all_day("trip", "Trip", date(2026, 11, 19), declined=True)
    calendar.add_event("group", "Study group", at(19, 18, 30), at(19, 19, 30))
    calendar.add_event("fyi", "Office hours", at(19, 19), at(19, 20), transparent=True)
    calendar.add_event("club", "Club meeting", at(19, 20), at(19, 21), declined=True)
    calendar.add_event("before", "Class", at(19, 17), at(19, 19))  # ends as the range starts
    calendar.add_event("after", "Dinner", at(19, 21), at(19, 22))  # starts as it ends
    user_calendar = await _open(http, fallback=CHICAGO)

    found = await user_calendar.conflicts(DateRange(at(19, 19), at(19, 21)))

    assert [e.title for e in found.events] == ["Conference", "Study group"]
    assert found.truncated is False


async def test_free_time_is_the_hours_left_by_busy_events_and_names_the_ones_in_the_way(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    calendar.add_event("morning", "Lecture", at(20, 9), at(20, 10, 15))  # before the hours
    calendar.add_event("group", "Study group", at(20, 16), at(20, 17))
    calendar.add_event("fyi", "Office hours", at(20, 18), at(20, 19), transparent=True)
    calendar.add_event("no", "Optional sync", at(20, 19), at(20, 20), declined=True)
    calendar.add_all_day("trip", "Trip", date(2026, 11, 21))  # Busy all Saturday
    user_calendar = await _open(http, fallback=CHICAGO)

    free = await user_calendar.free_time(
        DateRange(at(20, 0), at(22, 0)),
        min_duration=timedelta(minutes=30),
        earliest_hour=15,
        latest_hour=22,
    )

    assert [(s.start, s.end) for s in free.slots] == [
        (at(20, 15), at(20, 16)),
        (at(20, 17), at(20, 22)),
    ]
    assert [e.title for e in free.conflicts] == ["Study group", "Trip"]
    assert free.truncated is False
    assert len(calendar.ranges) == 1  # one events.list answers both


async def test_more_events_than_google_returns_in_one_page_is_reported_as_truncated(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    for n in range(101):  # Google returns 100 at most
        start = at(20, 8) + timedelta(minutes=5 * n)
        calendar.add_event(f"e{n}", "Slot", start, start + timedelta(minutes=5))
    user_calendar = await _open(http, fallback=CHICAGO)
    friday = DateRange(at(20, 0), at(21, 0))

    listed = await user_calendar.events(friday)
    conflicts = await user_calendar.conflicts(friday)
    free = await user_calendar.free_time(
        friday, min_duration=timedelta(minutes=30), earliest_hour=8, latest_hour=22
    )

    assert len(listed.events) == 100
    assert (listed.truncated, conflicts.truncated, free.truncated) == (True, True, True)


async def test_insert_adds_one_bot_created_event_and_returns_it_in_the_user_timezone(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    user_calendar = await _open(http, fallback=CHICAGO)

    event = await user_calendar.insert(
        title="Coffee",
        start=at(20, 21, tz=ZoneInfo("UTC")),
        end=at(20, 22, tz=ZoneInfo("UTC")),
        description="w/ Sam",
        location="Mo's",
    )

    assert (event.title, event.start, event.end) == ("Coffee", at(20, 15), at(20, 16))
    assert event.start.tzinfo == CHICAGO
    assert (event.bot_created, event.location, event.all_day) == (True, "Mo's", False)
    [stored] = calendar.events
    assert stored["description"] == "w/ Sam"
    assert stored["extendedProperties"]["private"]["botCreated"] == "true"


async def test_event_finds_one_event_by_id_and_says_none_for_an_unknown_one(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    calendar.add_event("gym", "Gym", at(19, 7), at(19, 8), bot_created=True)
    user_calendar = await _open(http, fallback=CHICAGO)

    found = await user_calendar.event("gym")

    assert found is not None
    assert (found.title, found.start, found.end, found.bot_created) == (
        "Gym",
        at(19, 7),
        at(19, 8),
        True,
    )
    assert await user_calendar.event("nope") is None


async def test_patch_changes_only_the_given_fields_and_returns_the_event_in_the_user_timezone(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    calendar.add_event("gym", "Gym", at(19, 7), at(19, 8), location="Rec", bot_created=True)
    user_calendar = await _open(http, fallback=CHICAGO)

    moved = await user_calendar.patch(
        "gym", start=at(20, 13, tz=ZoneInfo("UTC")), end=at(20, 14, tz=ZoneInfo("UTC"))
    )
    renamed = await user_calendar.patch("gym", title="Lift", description="legs")

    assert (moved.start, moved.end, moved.location) == (at(20, 7), at(20, 8), "Rec")
    assert (renamed.title, renamed.start) == ("Lift", at(20, 7))
    [stored] = calendar.events
    assert (stored["summary"], stored["description"], stored["location"]) == (
        "Lift",
        "legs",
        "Rec",
    )
    assert stored["extendedProperties"]["private"]["botCreated"] == "true"


async def test_delete_removes_the_event_and_says_false_when_it_was_already_gone(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    calendar.add_event("e1", "Dentist", at(20, 15), at(20, 16))
    calendar.add_event("e2", "Lunch", at(20, 12), at(20, 13))
    user_calendar = await _open(http, fallback=CHICAGO)

    assert await user_calendar.delete("e1") is True
    assert [e["id"] for e in calendar.events] == ["e2"]
    assert await user_calendar.delete("e1") is False
    assert await user_calendar.delete("never") is False
    assert calendar.deletes == ["e1", "e1", "never"]


async def test_a_cancelled_event_google_still_returns_by_id_counts_as_gone(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    calendar.add_event("gym", "Gym", at(19, 7), at(19, 8), bot_created=True)
    calendar.cancel("gym")  # deleted elsewhere: events.get still answers 200, status cancelled
    user_calendar = await _open(http, fallback=CHICAGO)

    assert await user_calendar.event("gym") is None
    assert await user_calendar.delete("gym") is False


async def test_conflicts_ignoring_an_event_leave_out_only_that_event(
    http: httpx.AsyncClient, calendar: FakeCalendar
) -> None:
    calendar.add_event("gym", "Gym", at(19, 17), at(19, 18), bot_created=True)
    calendar.add_event("call", "Call", at(19, 17, 30), at(19, 18, 30))
    user_calendar = await _open(http, fallback=CHICAGO)

    found = await user_calendar.conflicts(DateRange(at(19, 17), at(19, 19)), ignoring="gym")

    assert [e.id for e in found.events] == ["call"]


# --- zone_or_default ----------------------------------------------------------------------------


def test_zone_or_default_gives_the_named_zone() -> None:
    assert zone_or_default("Europe/London") == LONDON


@pytest.mark.parametrize("name", [None, "", "Not/AZone", "america/chicago"])
def test_zone_or_default_falls_back_to_default_timezone(
    name: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEFAULT_TIMEZONE", "Asia/Tokyo")
    get_settings.cache_clear()
    assert zone_or_default(name) == ZoneInfo("Asia/Tokyo")
