"""Free-slot math: busy intervals in, free slots out, clipped to daily hour windows."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from app.core.free_time import Interval, free_slots

CHICAGO = ZoneInfo("America/Chicago")
HOUR = timedelta(hours=1)


def at(
    day: int, hour: int, minute: int = 0, *, month: int = 11, tz: ZoneInfo = CHICAGO
) -> datetime:
    return datetime(2026, month, day, hour, minute, tzinfo=tz)


def slots(
    busy: list[Interval],
    start: datetime,
    end: datetime,
    *,
    minutes: int = 60,
    earliest: int = 8,
    latest: int = 22,
    tz: ZoneInfo = CHICAGO,
) -> list[tuple[str, str]]:
    found = free_slots(
        busy,
        start,
        end,
        tz=tz,
        min_duration=timedelta(minutes=minutes),
        earliest_hour=earliest,
        latest_hour=latest,
    )
    return [(f"{s.start:%d %H:%M}", f"{s.end:%d %H:%M}") for s in found]


def test_an_empty_day_is_free_for_the_whole_hour_window() -> None:
    assert slots([], at(20, 0), at(21, 0)) == [("20 08:00", "20 22:00")]


def test_a_busy_interval_splits_the_window() -> None:
    busy = [Interval(at(20, 12), at(20, 13))]
    assert slots(busy, at(20, 0), at(21, 0)) == [("20 08:00", "20 12:00"), ("20 13:00", "20 22:00")]


def test_adjacent_busy_intervals_leave_no_sliver_between_them() -> None:
    busy = [Interval(at(20, 12), at(20, 13)), Interval(at(20, 13), at(20, 14))]
    assert slots(busy, at(20, 0), at(21, 0)) == [("20 08:00", "20 12:00"), ("20 14:00", "20 22:00")]


def test_overlapping_and_unsorted_busy_intervals_merge() -> None:
    busy = [Interval(at(20, 15), at(20, 17)), Interval(at(20, 9), at(20, 16))]
    assert slots(busy, at(20, 0), at(21, 0)) == [("20 08:00", "20 09:00"), ("20 17:00", "20 22:00")]


def test_slots_shorter_than_the_duration_are_dropped() -> None:
    busy = [Interval(at(20, 8, 30), at(20, 21, 15))]
    assert slots(busy, at(20, 0), at(21, 0), minutes=50) == []
    assert slots(busy, at(20, 0), at(21, 0), minutes=30) == [
        ("20 08:00", "20 08:30"),
        ("20 21:15", "20 22:00"),
    ]


def test_a_slot_exactly_as_long_as_the_duration_is_kept() -> None:
    busy = [Interval(at(20, 9), at(20, 22))]
    assert slots(busy, at(20, 0), at(21, 0), minutes=60) == [("20 08:00", "20 09:00")]


def test_the_range_clips_the_hour_window() -> None:
    assert slots([], at(20, 15), at(20, 18)) == [("20 15:00", "20 18:00")]


def test_narrowed_hours_apply_to_every_day_of_a_multi_day_range() -> None:
    assert slots([], at(21, 0), at(23, 0), earliest=18, latest=22) == [
        ("21 18:00", "21 22:00"),
        ("22 18:00", "22 22:00"),
    ]


def test_a_busy_interval_spanning_midnight_blocks_both_days() -> None:
    busy = [Interval(at(20, 20), at(21, 9))]
    assert slots(busy, at(20, 0), at(22, 0)) == [
        ("20 08:00", "20 20:00"),
        ("21 09:00", "21 22:00"),
    ]


def test_a_fully_booked_range_has_no_free_slots() -> None:
    busy = [Interval(at(20, 0), at(22, 0))]
    assert slots(busy, at(20, 0), at(22, 0)) == []


def test_a_latest_hour_of_24_runs_to_midnight() -> None:
    assert slots([], at(20, 0), at(21, 0), earliest=20, latest=24) == [("20 20:00", "21 00:00")]


def test_the_fall_back_day_has_a_real_25_hour_day_but_wall_clock_windows() -> None:
    # Nov 1, 2026: clocks go back at 2am. The 8-22 window is 14 real hours, 08:00 CST to 22:00 CST.
    found = free_slots(
        [],
        at(1, 0),
        at(2, 0),
        tz=CHICAGO,
        min_duration=HOUR,
        earliest_hour=8,
        latest_hour=22,
    )
    assert [(s.start.isoformat(), s.end.isoformat()) for s in found] == [
        ("2026-11-01T08:00:00-06:00", "2026-11-01T22:00:00-06:00")
    ]


def test_a_spring_forward_weekend_keeps_the_window_in_local_time() -> None:
    # Mar 8, 2026: clocks go forward at 2am, so Sat is CST (-6) and Sun is CDT (-5).
    start, end = at(7, 0, month=3), at(9, 0, month=3)
    found = free_slots(
        [Interval(at(8, 0, month=3), at(8, 9, month=3))],
        start,
        end,
        tz=CHICAGO,
        min_duration=HOUR,
        earliest_hour=8,
        latest_hour=22,
    )
    assert [(s.start.isoformat(), s.end.isoformat()) for s in found] == [
        ("2026-03-07T08:00:00-06:00", "2026-03-07T22:00:00-06:00"),
        ("2026-03-08T09:00:00-05:00", "2026-03-08T22:00:00-05:00"),
    ]


def test_hour_windows_follow_a_non_default_timezone() -> None:
    tokyo = ZoneInfo("Asia/Tokyo")
    # Busy 12:00-13:00 Tokyo is 21:00-22:00 the evening before in Chicago.
    busy = [Interval(at(20, 12, tz=tokyo), at(20, 13, tz=tokyo))]
    found = free_slots(
        busy,
        at(20, 0, tz=tokyo),
        at(21, 0, tz=tokyo),
        tz=tokyo,
        min_duration=HOUR,
        earliest_hour=9,
        latest_hour=18,
    )
    assert [(f"{s.start:%H:%M}", f"{s.end:%H:%M}") for s in found] == [
        ("09:00", "12:00"),
        ("13:00", "18:00"),
    ]
    assert all(s.start.utcoffset() == timedelta(hours=9) for s in found)
