from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from app.core.dates import (
    DateRange,
    DateResolutionError,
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
