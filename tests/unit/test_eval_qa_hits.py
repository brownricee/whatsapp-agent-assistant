"""Hit rate at 5 for the syllabus Q&A eval (#75): a hit is any top-5 result whose section, or page
when the reference has no section, matches the reference."""

import pytest

from evals.qa.scoring import Found, Reference, hit_rate, is_hit

LATE = Found("Late Work", 3)
GRADING = Found("Grading", 1)
NO_HEADING_P2 = Found(None, 2)


@pytest.mark.parametrize(
    ("reference", "results", "hit"),
    [
        # by section
        (Reference("Late Work", 3), [LATE], True),
        (Reference("Late Work", 3), [GRADING, LATE], True),
        (Reference("late work:", 3), [Found("Late  Work", 4)], True),  # case, colon, spacing
        (Reference("Late Work", 3), [Found("Late Work Policy", 3)], False),  # same page, not it
        (Reference("Late Work", 3), [GRADING, NO_HEADING_P2], False),
        (Reference("Late Work", 3), [Found(None, 3)], False),  # the page alone is not enough
        # by page, when the reference text is under no heading
        (Reference(None, 2), [NO_HEADING_P2], True),
        (Reference(None, 2), [Found("Attendance", 2)], True),
        (Reference(None, 2), [Found(None, 3)], False),
        # only the top 5 count
        (Reference("Late Work", 3), [GRADING] * 5 + [LATE], False),
        (Reference("Late Work", 3), [GRADING] * 4 + [LATE], True),
        # nothing found
        (Reference("Late Work", 3), [], False),
    ],
)
def test_is_hit(reference: Reference, results: list[Found], hit: bool) -> None:
    assert is_hit(reference, results) is hit


def test_hit_rate_with_its_wilson_interval() -> None:
    rate = hit_rate([True, True, True, False])
    assert (rate.hits, rate.questions, rate.rate) == (3, 4, 0.75)
    # Hand-computed Wilson 95% for 3/4.
    assert (rate.interval.low, rate.interval.high) == pytest.approx((0.3006, 0.9544), abs=1e-4)
    assert hit_rate([]).rate == 0.0
