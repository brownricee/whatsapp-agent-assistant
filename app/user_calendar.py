"""UserCalendar: the user's primary Google Calendar, as the tools see it."""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.core.config import get_settings
from app.core.dates import DateRange
from app.core.free_time import Interval, daily_windows, free_slots
from app.integrations.google_calendar import CalendarClient, CalendarError, CalendarEvent


def zone_named(name: str | None) -> ZoneInfo | None:
    """The zone for an IANA name (surrounding whitespace ignored), or None when it is not one
    (unknown, or another spelling of a real zone file, which ``ZoneInfo`` can accept on a
    case-insensitive filesystem)."""
    name = (name or "").strip()
    if not name:
        return None
    try:
        zone = ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return None
    return zone if zone.key == name else None


def zone_or_default(name: str | None) -> ZoneInfo:
    """The zone for an IANA name, else (no name, or not one) ``DEFAULT_TIMEZONE``."""
    return zone_named(name) or ZoneInfo(get_settings().default_timezone)


@dataclass(frozen=True)
class Event:
    """One occurrence, in the User Timezone. An all-day event runs from midnight (User Timezone) of
    its first day to midnight after its last (``end`` is exclusive, as for every event)."""

    id: str
    title: str
    start: datetime
    end: datetime
    all_day: bool
    recurring: bool
    location: str | None
    bot_created: bool


@dataclass(frozen=True)
class Events:
    events: list[Event]  # time order; on one day the all-day events come first
    truncated: bool  # Google had more than it returned


@dataclass(frozen=True)
class FreeTime:
    slots: list[Interval]  # in the User Timezone, time order
    conflicts: list[Event]  # the Busy events inside the daily hours, time order
    truncated: bool  # Google had more events than it returned: the answer may be incomplete


def _busy(event: CalendarEvent) -> bool:
    """The Busy rule: an event counts unless it is shown as Free or the user declined it."""
    return not (event.transparent or event.declined)


class UserCalendar:
    def __init__(self, client: CalendarClient, tz: ZoneInfo) -> None:
        self._client = client
        self.tz = tz

    @classmethod
    async def open(cls, client: CalendarClient, *, fallback: ZoneInfo) -> "UserCalendar":
        """Read the User Timezone from Google; ``fallback`` when Google cannot be reached or
        gives a name that is not a usable IANA zone. ``GoogleAccessLost`` passes through."""
        try:
            from_google = zone_named(await client.primary_timezone())
        except CalendarError:
            from_google = None
        return cls(client, from_google or fallback)

    async def events(self, span: DateRange, *, query: str | None = None) -> Events:
        """Every event overlapping ``span``, Busy or not; with ``query``, only those Google
        matches on it (title, description, location and the like)."""
        return await self._list(span, query=query, busy_only=False)

    async def conflicts(self, span: DateRange, *, ignoring: str | None = None) -> Events:
        """The Busy events overlapping ``span``: the Conflicts booking it would have. ``ignoring``
        is the id of an event being moved, which is never in its own way."""
        found = await self._list(span, query=None, busy_only=True)
        if ignoring is None:
            return found
        return Events([e for e in found.events if e.id != ignoring], found.truncated)

    async def free_time(
        self,
        span: DateRange,
        *,
        min_duration: timedelta,
        earliest_hour: int,
        latest_hour: int,
    ) -> FreeTime:
        """Free slots of at least ``min_duration`` inside each day's ``earliest_hour`` to
        ``latest_hour`` (User Timezone) in ``span``, and the Busy events that fall in those
        hours."""
        busy = await self._list(span, query=None, busy_only=True)
        windows = daily_windows(
            span.start,
            span.end,
            tz=self.tz,
            earliest_hour=earliest_hour,
            latest_hour=latest_hour,
        )
        slots = free_slots(
            [Interval(e.start, e.end) for e in busy.events],
            span.start,
            span.end,
            tz=self.tz,
            min_duration=min_duration,
            earliest_hour=earliest_hour,
            latest_hour=latest_hour,
        )
        in_the_way = [
            e for e in busy.events if any(e.start < w.end and e.end > w.start for w in windows)
        ]
        return FreeTime(
            [Interval(s.start.astimezone(self.tz), s.end.astimezone(self.tz)) for s in slots],
            in_the_way,
            busy.truncated,
        )

    async def insert(
        self,
        *,
        title: str,
        start: datetime | date,
        end: datetime | date,
        description: str | None = None,
        location: str | None = None,
        transparent: bool = False,
    ) -> Event:
        """Add one event, marked as a Bot-created Event; the event as stored. Timed (aware
        datetimes) or all-day (dates, ``end`` the day after the last); ``transparent`` shows it
        as Free, so it is never a Conflict."""
        created = await self._client.insert_event(
            title=title,
            start=start,
            end=end,
            description=description,
            location=location,
            transparent=transparent,
        )
        return self._in_user_timezone(created)

    async def event(self, event_id: str) -> Event | None:
        """One event (or one occurrence of a recurring event) by id; None if there is none."""
        found = await self._client.get_event(event_id)
        return None if found is None else self._in_user_timezone(found)

    async def patch(
        self,
        event_id: str,
        *,
        title: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        description: str | None = None,
        location: str | None = None,
    ) -> Event:
        """Change the given fields of one event (aware datetimes; an occurrence's id changes only
        that occurrence); the event as stored. Whether it may be changed is the caller's call."""
        patched = await self._client.patch_event(
            event_id,
            title=title,
            start=start,
            end=end,
            description=description,
            location=location,
        )
        return self._in_user_timezone(patched)

    async def delete(self, event_id: str) -> bool:
        """Delete one event (an occurrence's id deletes only that occurrence): True if it was
        deleted, False if it was already gone."""
        return await self._client.delete_event(event_id)

    async def _list(self, span: DateRange, *, query: str | None, busy_only: bool) -> Events:
        found = await self._client.list_events(span.start, span.end, query=query)
        events = [self._in_user_timezone(e) for e in found.events if _busy(e) or not busy_only]
        events.sort(key=lambda e: (e.start.date(), not e.all_day, e.start))
        return Events(events, found.truncated)

    def _at(self, moment: datetime | date) -> datetime:
        if isinstance(moment, datetime):
            return moment.astimezone(self.tz)
        return datetime.combine(moment, time(0), tzinfo=self.tz)

    def _in_user_timezone(self, event: CalendarEvent) -> Event:
        return Event(
            id=event.id,
            title=event.title,
            start=self._at(event.start),
            end=self._at(event.end),
            all_day=event.all_day,
            recurring=event.recurring,
            location=event.location,
            bot_created=event.bot_created,
        )
