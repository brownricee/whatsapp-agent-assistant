"""The extraction evals' scorers (#74).

Deadlines: a predicted Deadline matches a labelled one when the type matches, the date is within
±1 day and the title fuzzy-matches; matching is one-to-one. Precision is matches over predicted,
recall matches over labelled, date-exact the share of matches on the same day. Grading: the share
of courses whose extracted weights all equal the labels. Expected numbers are worked by hand.
"""

from datetime import date

import pytest

from evals.extraction.runner import _count_cell
from evals.extraction.scoring import (
    DeadlineItem,
    DeadlineScore,
    Weight,
    estimate_deadlines,
    estimate_grading,
    failure_category,
    per_syllabus_mean,
    per_syllabus_over_runs,
    pooled,
    score_deadlines,
    score_grading,
)
from evals.stats import Interval

POOLED_RECALL_CI = (15 / 29, 11 / 12)  # fixed-seed values (seed 3, 1000 resamples)
MEAN_RECALL_CI = (0.525, 0.95)


def d(title: str, day: str | None, type_: str = "assignment") -> DeadlineItem:
    return DeadlineItem(title=title, type=type_, day=date.fromisoformat(day) if day else None)


def test_one_exact_match_scores_full_marks() -> None:
    result = score_deadlines(
        {"cs429": [d("Homework 1", "2026-09-04")]},
        {"cs429": [d("Homework 1", "2026-09-04")]},
    )
    assert (result.labelled, result.predicted, result.matched, result.exact) == (1, 1, 1, 1)
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.date_exact == 1.0


@pytest.mark.parametrize(
    ("label", "prediction"),
    [
        # the date within a day either way
        (d("Homework 1", "2026-09-04"), d("Homework 1", "2026-09-05")),
        (d("Homework 1", "2026-09-04"), d("Homework 1", "2026-09-03")),
        # fuzzy titles: case, short forms, extra words, small spelling differences
        (d("Homework 1", "2026-09-04"), d("homework 1", "2026-09-04")),
        (d("Quizzes", "2026-09-04", "quiz"), d("Quiz", "2026-09-04", "quiz")),
        (d("Homework 3", "2026-09-04"), d("HW 3", "2026-09-04")),
        (d("Homework 3", "2026-09-04"), d("HW3", "2026-09-04")),
        (d("Midterm", "2026-10-08", "exam"), d("Midterm Exam", "2026-10-08", "exam")),
        (d("Exam 1", "2026-10-08", "exam"), d("Exam 1 (in class)", "2026-10-08", "exam")),
        (d("Programming Assignment 2", "2026-09-04"), d("Programing Assignment 2", "2026-09-04")),
        (
            d("Final Project Report", "2026-12-04", "project"),
            d("Final project: report", "2026-12-04", "project"),
        ),
    ],
)
def test_pairs_that_match(label: DeadlineItem, prediction: DeadlineItem) -> None:
    assert score_deadlines({"c": [label]}, {"c": [prediction]}).matched == 1


@pytest.mark.parametrize(
    ("label", "prediction"),
    [
        # two days off
        (d("Homework 1", "2026-09-04"), d("Homework 1", "2026-09-06")),
        (d("Homework 1", "2026-09-04"), d("Homework 1", "2026-09-02")),
        # another type
        (d("Quiz 1", "2026-09-04", "quiz"), d("Quiz 1", "2026-09-04", "assignment")),
        # another number is another Deadline
        (d("Homework 3", "2026-09-04"), d("Homework 4", "2026-09-04")),
        (d("Exam 1", "2026-10-08", "exam"), d("Exam", "2026-10-08", "exam")),
        # unrelated titles
        (d("Lab report", "2026-09-04"), d("Reading response", "2026-09-04")),
        (d("Presentation", "2026-11-12", "project"), d("Participation", "2026-11-12", "project")),
        # an extracted Deadline with no date matches nothing
        (d("Homework 1", "2026-09-04"), d("Homework 1", None)),
    ],
)
def test_pairs_that_do_not_match(label: DeadlineItem, prediction: DeadlineItem) -> None:
    assert score_deadlines({"c": [label]}, {"c": [prediction]}).matched == 0


def test_matching_is_one_to_one() -> None:
    # The same Deadline extracted twice matches once; the extra one counts against precision.
    result = score_deadlines(
        {"c": [d("Homework 1", "2026-09-04")]},
        {"c": [d("Homework 1", "2026-09-04"), d("HW 1", "2026-09-04")]},
    )
    assert (result.matched, result.precision, result.recall) == (1, 0.5, 1.0)
    # Two labelled quizzes a day apart, one extracted: one match.
    result = score_deadlines(
        {"c": [d("Quiz", "2026-09-04", "quiz"), d("Quiz", "2026-09-05", "quiz")]},
        {"c": [d("Quiz", "2026-09-05", "quiz")]},
    )
    assert (result.matched, result.exact, result.recall) == (1, 1, 0.5)


def test_matching_finds_the_most_pairs() -> None:
    # Exam A (Oct 8) could take either prediction; Exam B (Oct 7) only the Oct 8 one. Pairing
    # A with its same-day prediction would leave B unmatched: the most pairs is two, both a day off.
    result = score_deadlines(
        {"c": [d("Exam", "2026-10-08", "exam"), d("Exam", "2026-10-07", "exam")]},
        {"c": [d("Exam", "2026-10-08", "exam"), d("Exam", "2026-10-09", "exam")]},
    )
    assert (result.matched, result.exact, result.date_exact) == (2, 0, 0.0)


def test_metrics_sum_over_courses() -> None:
    labels = {
        "a": [
            d("Homework 1", "2026-09-04"),
            d("Homework 2", "2026-09-11"),
            d("Midterm", "2026-10-08", "exam"),
            d("Final project", "2026-12-04", "project"),
        ],
        "b": [d("Quiz 1", "2026-09-10", "quiz"), d("Quiz 2", "2026-09-24", "quiz")],
        "c": [d("Paper", "2026-11-01")],  # its run failed: no prediction
    }
    predictions = {
        "a": [
            d("HW 1", "2026-09-04"),  # exact
            d("Homework 2", "2026-09-12"),  # a day off
            d("Midterm Exam", "2026-10-09", "quiz"),  # wrong type
        ],
        "b": [
            d("Quiz 1", "2026-09-10", "quiz"),  # exact
            d("Quiz 2", "2026-09-24", "quiz"),  # exact
            d("Quiz 3", "2026-10-08", "quiz"),  # not labelled
        ],
    }
    result = score_deadlines(labels, predictions)
    assert (result.labelled, result.predicted, result.matched, result.exact) == (7, 6, 4, 3)
    assert result.precision == pytest.approx(4 / 6)
    assert result.recall == pytest.approx(4 / 7)
    assert result.date_exact == pytest.approx(3 / 4)
    per_course = {
        course: (s.labelled, s.predicted, s.matched, s.exact)
        for course, s in result.per_course.items()
    }
    assert per_course == {"a": (4, 3, 2, 1), "b": (2, 3, 2, 2), "c": (1, 0, 0, 0)}


def test_no_deadlines_scores_zero_not_an_error() -> None:
    result = score_deadlines({"c": []}, {"c": []})
    assert (result.precision, result.recall, result.date_exact) == (0.0, 0.0, 0.0)


SCHEME = [Weight("Homework", 0.3), Weight("Exams", 0.5), Weight("Quizzes", 0.2)]


@pytest.mark.parametrize(
    "extracted",
    [
        SCHEME,
        # any order, names fuzzy (case, plural, extra words)
        [Weight("quizzes", 0.2), Weight("Homeworks", 0.3), Weight("Exams", 0.5)],
        [Weight("Homework assignments", 0.3), Weight("Exams", 0.5), Weight("Quiz", 0.2)],
        # floating-point noise is not a wrong weight
        [Weight("Homework", 0.1 + 0.2), Weight("Exams", 0.5), Weight("Quizzes", 0.2)],
    ],
)
def test_a_course_with_every_weight_right(extracted: list[Weight]) -> None:
    result = score_grading({"c": SCHEME}, {"c": extracted})
    assert (result.courses, result.all_correct, result.share) == (1, 1, 1.0)
    assert result.per_course == {"c": True}


@pytest.mark.parametrize(
    "extracted",
    [
        # one weight wrong
        [Weight("Homework", 0.25), Weight("Exams", 0.5), Weight("Quizzes", 0.2)],
        # the weights swapped between components
        [Weight("Homework", 0.2), Weight("Exams", 0.5), Weight("Quizzes", 0.3)],
        # a component missing, or one too many
        [Weight("Homework", 0.3), Weight("Exams", 0.5)],
        [*SCHEME, Weight("Participation", 0.0)],
        # none extracted
        [],
    ],
)
def test_a_course_with_any_weight_wrong(extracted: list[Weight]) -> None:
    result = score_grading({"c": SCHEME}, {"c": extracted})
    assert (result.all_correct, result.share, result.per_course) == (0, 0.0, {"c": False})


def test_grading_share_over_courses() -> None:
    labels = {
        "a": SCHEME,
        "b": [Weight("Labs", 0.4), Weight("Final", 0.6)],
        "c": [Weight("Papers", 1.0)],  # its run failed: no prediction
        "d": [],  # the syllabus states no scheme, and none was extracted
    }
    predictions = {
        "a": list(reversed(SCHEME)),
        "b": [Weight("Labs", 0.6), Weight("Final", 0.4)],
        "d": [],
    }
    result = score_grading(labels, predictions)
    assert (result.courses, result.all_correct) == (4, 2)
    assert result.share == 0.5
    assert result.per_course == {"a": True, "b": False, "c": False, "d": True}


def test_matching_keeps_a_same_day_pair_when_another_pairing_has_as_many_matches() -> None:
    # Quiz A (Oct 10) could pair with Oct 10 or Oct 9, Quiz B (Oct 11) with Oct 10 or Oct 12.
    # Two pairs either way; the best keeps A on its own day: one same-day match, not none.
    result = score_deadlines(
        {"c": [d("Quiz", "2026-10-10", "quiz"), d("Quiz", "2026-10-11", "quiz")]},
        {
            "c": [
                d("Quiz", "2026-10-10", "quiz"),
                d("Quiz", "2026-10-09", "quiz"),
                d("Quiz", "2026-10-12", "quiz"),
            ]
        },
    )
    assert (result.matched, result.exact) == (2, 1)


# Repeats and intervals (#85): pooled over Deadlines and averaged per syllabus, with bootstrap
# intervals over syllabi.
def _counts(labelled: int, predicted: int, matched: int, exact: int) -> DeadlineScore:
    return DeadlineScore(labelled, predicted, matched, exact)


def test_runs_are_summed_per_syllabus() -> None:
    run_one = {"a": _counts(4, 3, 2, 1), "b": _counts(1, 0, 0, 0)}
    run_two = {"a": _counts(4, 4, 3, 3), "b": _counts(1, 1, 1, 1)}
    summed = per_syllabus_over_runs([run_one, run_two])
    assert summed == {"a": _counts(8, 7, 5, 4), "b": _counts(2, 1, 1, 1)}


def test_pooled_and_per_syllabus_means() -> None:
    # One big syllabus and two small ones: pooling lets the big one dominate.
    syllabi = {
        "big": _counts(15, 15, 15, 15),  # precision 1, recall 1, date-exact 1
        "small": _counts(4, 2, 1, 0),  # precision 1/2, recall 1/4, date-exact 0
        "none": _counts(0, 0, 0, 0),  # every metric undefined: left out of the mean
    }
    assert pooled(syllabi.values(), "precision") == pytest.approx(16 / 17)
    assert pooled(syllabi.values(), "recall") == pytest.approx(16 / 19)
    assert pooled(syllabi.values(), "date_exact") == pytest.approx(15 / 16)
    assert per_syllabus_mean(syllabi.values(), "precision") == pytest.approx(0.75)
    assert per_syllabus_mean(syllabi.values(), "recall") == pytest.approx(0.625)
    assert per_syllabus_mean(syllabi.values(), "date_exact") == pytest.approx(0.5)
    assert pooled([_counts(0, 0, 0, 0)], "precision") is None
    assert per_syllabus_mean([_counts(3, 0, 0, 0)], "precision") is None


def test_estimates_bootstrap_over_syllabi_with_a_fixed_seed() -> None:
    syllabi = {
        "a": _counts(10, 10, 9, 9),
        "b": _counts(5, 6, 3, 2),
        "c": _counts(2, 2, 2, 1),
        "d": _counts(8, 5, 4, 4),
    }
    estimate = estimate_deadlines(syllabi, "recall", seed=3, resamples=1000)
    assert estimate.pooled == pytest.approx(18 / 25)
    assert estimate.per_syllabus_mean == pytest.approx((0.9 + 0.6 + 1.0 + 0.5) / 4)
    assert estimate == estimate_deadlines(syllabi, "recall", seed=3, resamples=1000)
    assert estimate.pooled_interval is not None and estimate.mean_interval is not None
    assert estimate.pooled is not None
    assert estimate.pooled_interval.low <= estimate.pooled <= estimate.pooled_interval.high
    # Fixed-seed values.
    assert (estimate.pooled_interval.low, estimate.pooled_interval.high) == pytest.approx(
        POOLED_RECALL_CI, abs=1e-9
    )
    assert (estimate.mean_interval.low, estimate.mean_interval.high) == pytest.approx(
        MEAN_RECALL_CI, abs=1e-9
    )


def test_one_syllabus_has_an_interval_of_no_width() -> None:
    estimate = estimate_deadlines({"a": _counts(4, 2, 1, 1)}, "precision", resamples=50)
    assert estimate.pooled_interval == Interval(0.5, 0.5)


def test_grading_is_estimated_per_syllabus_over_runs() -> None:
    share, interval = estimate_grading(
        {"a": [True, True, True], "b": [True, False, False]}, seed=1, resamples=500
    )
    assert share == pytest.approx((1 + 1 / 3) / 2)
    assert interval is not None and interval.low <= share <= interval.high


def test_counts_with_nothing_counted_are_undefined_not_zero() -> None:
    """Precision with nothing predicted is undefined, as the pooled column shows it (n/a)."""
    assert _count_cell(0, 0) == "n/a (0/0)"
    assert _count_cell(1, 2) == "50.0% (1/2)"


@pytest.mark.parametrize(
    ("counts", "grading", "category"),
    [
        (DeadlineScore(1, 1, 1, 1), True, None),
        (DeadlineScore(1, 2, 1, 1), True, "extraction-spurious"),
        (DeadlineScore(1, 1, 1, 0), True, "date-resolution"),
        (DeadlineScore(0, 0, 0, 0), False, "entity-resolution"),
    ],
)
def test_primary_syllabus_failure(
    counts: DeadlineScore, grading: bool, category: str | None
) -> None:
    assert failure_category(counts, grading) == category
