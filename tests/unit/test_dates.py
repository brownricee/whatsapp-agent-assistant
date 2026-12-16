from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest

from app.core.dates import (
    DateRange,
    DateResolutionError,
    Term,
    add_duration,
    resolve_datetime,
    resolve_range,
)

CHICAGO = ZoneInfo("America/Chicago")
TOKYO = ZoneInfo("Asia/Tokyo")
# Wednesday 2026-10-21, 10:00 local.
NOW = datetime(2026, 10, 21, 10, 0, tzinfo=CHICAGO)


def test_iso_local_datetime_is_read_in_the_given_timezone() -> None:
    assert resolve_datetime("2026-10-22T19:00", now=NOW, tz=CHICAGO) == datetime(
        2026, 10, 22, 19, 0, tzinfo=CHICAGO
    )
    assert resolve_datetime("2026-10-22T19:00", now=NOW, tz=TOKYO) == datetime(
        2026, 10, 22, 19, 0, tzinfo=TOKYO
    )


def test_weekday_means_the_nearest_upcoming_one() -> None:
    assert resolve_datetime("Thursday 7pm", now=NOW, tz=CHICAGO) == datetime(
        2026, 10, 22, 19, 0, tzinfo=CHICAGO
    )


def test_todays_weekday_counts_only_while_the_time_is_still_ahead() -> None:
    # NOW is Wednesday 10:00.
    assert resolve_datetime("Wednesday 7pm", now=NOW, tz=CHICAGO) == datetime(
        2026, 10, 21, 19, 0, tzinfo=CHICAGO
    )
    assert resolve_datetime("Wednesday 9am", now=NOW, tz=CHICAGO) == datetime(
        2026, 10, 28, 9, 0, tzinfo=CHICAGO
    )


def test_month_day_with_time() -> None:
    assert resolve_datetime("Oct 30 at 2pm", now=NOW, tz=CHICAGO) == datetime(
        2026, 10, 30, 14, 0, tzinfo=CHICAGO
    )


def local(year: int, month: int, day: int, hour: int = 0, tz: ZoneInfo = CHICAGO) -> datetime:
    return datetime(year, month, day, hour, tzinfo=tz)


# Monday 2026-10-19 through Sunday 2026-10-25, all at 15:00.
EVERY_WEEKDAY = [datetime(2026, 10, 19 + i, 15, 0, tzinfo=CHICAGO) for i in range(7)]


@pytest.mark.parametrize("now", EVERY_WEEKDAY, ids=lambda d: d.strftime("%A"))
class TestNamedRangesFromEveryWeekday:
    def test_this_week_is_monday_to_sunday(self, now: datetime) -> None:
        assert resolve_range("this week", now=now, tz=CHICAGO) == DateRange(
            local(2026, 10, 19), local(2026, 10, 26)
        )

    def test_next_week_is_the_following_monday_to_sunday(self, now: datetime) -> None:
        assert resolve_range("next week", now=now, tz=CHICAGO) == DateRange(
            local(2026, 10, 26), local(2026, 11, 2)
        )

    def test_this_weekend_is_the_coming_one_or_the_current_one(self, now: datetime) -> None:
        assert resolve_range("this weekend", now=now, tz=CHICAGO) == DateRange(
            local(2026, 10, 24), local(2026, 10, 26)
        )

    def test_next_weekend_is_the_one_after(self, now: datetime) -> None:
        assert resolve_range("next weekend", now=now, tz=CHICAGO) == DateRange(
            local(2026, 10, 31), local(2026, 11, 2)
        )

    def test_today_and_tomorrow_are_whole_days(self, now: datetime) -> None:
        today = now.replace(hour=0)
        assert resolve_range("today", now=now, tz=CHICAGO) == DateRange(
            today, add_duration(today, timedelta(days=1))
        )
        assert resolve_range("tomorrow", now=now, tz=CHICAGO) == DateRange(
            add_duration(today, timedelta(days=1)), add_duration(today, timedelta(days=2))
        )


@pytest.mark.parametrize(
    ("phrase", "start_hour", "end_hour"),
    [("morning", 8, 12), ("afternoon", 12, 17), ("evening", 17, 22)],
)
def test_parts_of_the_day(phrase: str, start_hour: int, end_hour: int) -> None:
    assert resolve_range(f"tomorrow {phrase}", now=NOW, tz=CHICAGO) == DateRange(
        local(2026, 10, 22, start_hour), local(2026, 10, 22, end_hour)
    )


def test_part_of_the_day_on_a_named_weekday() -> None:
    assert resolve_range("Friday evening", now=NOW, tz=CHICAGO) == DateRange(
        local(2026, 10, 23, 17), local(2026, 10, 23, 22)
    )


def test_a_date_with_no_time_is_a_whole_day_range() -> None:
    assert resolve_range("Oct 30", now=NOW, tz=CHICAGO) == DateRange(
        local(2026, 10, 30), local(2026, 10, 31)
    )


SPRING_FORWARD_EVE = datetime(2026, 3, 7, 12, 0, tzinfo=CHICAGO)  # DST starts Sun 2026-03-08


def test_spring_forward_gap_time_moves_to_the_first_valid_time() -> None:
    resolved = resolve_datetime("2026-03-08T02:30", now=SPRING_FORWARD_EVE, tz=CHICAGO)

    assert resolved == datetime(2026, 3, 8, 3, 0, tzinfo=CHICAGO)
    assert resolved.utcoffset() == timedelta(hours=-5)


def test_phrase_landing_in_the_spring_forward_gap_also_moves_forward() -> None:
    resolved = resolve_datetime("March 8 at 2:30am", now=SPRING_FORWARD_EVE, tz=CHICAGO)

    assert resolved == datetime(2026, 3, 8, 3, 0, tzinfo=CHICAGO)


def test_fall_back_ambiguous_time_takes_the_first_occurrence() -> None:
    resolved = resolve_datetime("2026-11-01T01:30", now=NOW, tz=CHICAGO)

    assert resolved.utcoffset() == timedelta(hours=-5)  # CDT, before clocks go back
    assert resolved.fold == 0


def test_durations_across_a_dst_change_are_wall_clock() -> None:
    start = datetime(2026, 3, 7, 19, 0, tzinfo=CHICAGO)

    assert add_duration(start, timedelta(days=1)) == datetime(2026, 3, 8, 19, 0, tzinfo=CHICAGO)
    # 1:30am + 1h is 2:30am wall-clock, inside the gap, so it moves to the first valid time.
    assert add_duration(
        datetime(2026, 3, 8, 1, 30, tzinfo=CHICAGO), timedelta(hours=1)
    ) == datetime(2026, 3, 8, 3, 0, tzinfo=CHICAGO)


def test_the_day_of_a_dst_change_runs_midnight_to_midnight() -> None:
    day = resolve_range("tomorrow", now=SPRING_FORWARD_EVE, tz=CHICAGO)

    assert day == DateRange(local(2026, 3, 8), local(2026, 3, 9))


def test_another_timezone_decides_which_day_it_is() -> None:
    # 20:00 UTC on Oct 21 is already Oct 22, 05:00 in Tokyo but still Oct 21, 15:00 in Chicago.
    instant = datetime(2026, 10, 21, 20, 0, tzinfo=ZoneInfo("UTC"))

    assert resolve_range("today", now=instant, tz=TOKYO) == DateRange(
        local(2026, 10, 22, tz=TOKYO), local(2026, 10, 23, tz=TOKYO)
    )
    assert resolve_range("today", now=instant, tz=CHICAGO) == DateRange(
        local(2026, 10, 21), local(2026, 10, 22)
    )
    assert resolve_datetime("tomorrow 9am", now=instant, tz=TOKYO) == local(
        2026, 10, 23, 9, tz=TOKYO
    )


@pytest.mark.parametrize("text", ["gibberish xyz", "", "2026-10-22T19:00+05:00"])
def test_unresolvable_text_raises_a_typed_error(text: str) -> None:
    with pytest.raises(DateResolutionError):
        resolve_datetime(text, now=NOW, tz=CHICAGO)
    with pytest.raises(DateResolutionError):
        resolve_range(text, now=NOW, tz=CHICAGO)


# A Fall term whose classes begin on a Wednesday: Week 1 is the Monday-to-Sunday week holding it.
FALL = Term(start=date(2026, 8, 26), end=date(2026, 12, 14))
SPRING = Term(start=date(2026, 1, 12), end=date(2026, 5, 4))  # DST starts Sun 2026-03-08
MONDAY, TUESDAY, THURSDAY, FRIDAY, SUNDAY = 0, 1, 3, 4, 6


def test_week_one_is_the_week_holding_the_first_day_of_term() -> None:
    assert FALL.day(week=1, weekday=THURSDAY) == date(2026, 8, 27)
    assert FALL.day(week=1, weekday=MONDAY) == date(2026, 8, 24)  # before classes begin
    assert FALL.day(week=6, weekday=THURSDAY) == date(2026, 10, 1)
    assert SPRING.day(week=1, weekday=MONDAY) == date(2026, 1, 12)


def test_a_week_and_weekday_keep_their_wall_clock_time_across_a_dst_change() -> None:
    before = SPRING.due(week=8, weekday=FRIDAY, at=time(23, 59), tz=CHICAGO)
    after = SPRING.due(week=9, weekday=FRIDAY, at=time(23, 59), tz=CHICAGO)

    assert before == datetime(2026, 3, 6, 23, 59, tzinfo=CHICAGO)
    assert after == datetime(2026, 3, 13, 23, 59, tzinfo=CHICAGO)
    # One hour less in real time between them: the clocks went forward.
    assert after.astimezone(UTC) - before.astimezone(UTC) == timedelta(days=7, hours=-1)
    assert FALL.due(week=10, weekday=SUNDAY, at=time(1, 30), tz=CHICAGO) == datetime(
        2026, 11, 1, 1, 30, tzinfo=CHICAGO, fold=0
    )  # the fall-back hour happens twice; the first one is meant


def test_the_term_runs_from_its_first_day_through_its_last_day() -> None:
    assert FALL.contains(date(2026, 8, 26))
    assert FALL.contains(date(2026, 12, 14))
    assert not FALL.contains(date(2026, 8, 25))
    assert not FALL.contains(date(2026, 12, 15))
    assert not FALL.contains(FALL.day(week=1, weekday=MONDAY))


def test_the_last_week_of_term_is_inside_and_the_week_after_is_not() -> None:
    assert FALL.day(week=16, weekday=MONDAY) == date(2026, 12, 7)
    assert FALL.contains(FALL.day(week=17, weekday=MONDAY))  # Dec 14, the last day of finals
    assert not FALL.contains(FALL.day(week=17, weekday=TUESDAY))


def test_a_term_with_no_known_end_only_bounds_the_start() -> None:
    open_ended = Term(start=date(2026, 8, 26))

    assert open_ended.contains(date(2027, 6, 1))
    assert not open_ended.contains(date(2026, 8, 25))
