"""The grade calculator (#57): what the owner needs, from weights, Grades and What-ifs.

Every expected answer is worked by hand in the case's comment. The scheme is Exams 40%,
Final 30%, Homework 30% unless a case says otherwise.
"""

import pytest

from app.grading.calculator import Grade, MissingCutoff, course_percent, needed_score
from app.grading.scheme import (
    Bonus,
    Cap,
    Component,
    DropLowest,
    GradingRule,
    KeepBest,
    Minimum,
    ReplaceLowest,
    ScaleLetter,
)

SCHEME = [
    Component(name="Exams", weight=0.4),
    Component(name="Final", weight=0.3),
    Component(name="Homework", weight=0.3),
]


def g(component: str, label: str, score: float, max_score: float = 100) -> Grade:
    return Grade(component=component, label=label, score=score, max_score=max_score)


EXAMS_85 = [g("Exams", "Exam 1", 80), g("Exams", "Exam 2", 90)]  # mean 85: 34 points


def test_one_uniform_percent_across_the_remaining_weight() -> None:
    # 34 + 0.6x >= 90  ->  x >= 93.33, so 93.4 to the next 0.1
    needed = needed_score(SCHEME, EXAMS_85, target=90)

    assert needed.status == "needed"
    assert needed.percent == 93.4
    assert needed.solved == ["Final", "Homework"]


@pytest.mark.parametrize(
    ("components", "grades", "target", "component", "what_ifs", "status", "percent", "solved"),
    [
        pytest.param(
            # Exams 34 + Homework 30 + 0.3x >= 90  ->  x >= 86.67
            SCHEME, [*EXAMS_85, g("Homework", "HW 1", 10, 10)], 90, "final", [],
            "needed", 86.7, ["Final"],
            id="named component",
        ),
        pytest.param(
            # Homework, ungraded, is remaining too: Exams 34 + 0.6x >= 90  ->  x >= 93.33
            SCHEME, EXAMS_85, 90, "Final", [],
            "needed", 93.4, ["Final", "Homework"],
            id="named component with other remaining work",
        ),
        pytest.param(
            # Homework is the mean of its percents (90 and 70, so 80: 24 points), not of its
            # points (25/30). Exams 34 + 24 + 0.3x >= 80  ->  x >= 73.33
            SCHEME, [*EXAMS_85, g("Homework", "HW 1", 18, 20), g("Homework", "HW 2", 7, 10)],
            80, None, [],
            "needed", 73.4, ["Final"],
            id="partly graded components count at their average",
        ),
        pytest.param(
            # The named component already has a Grade: the unknown is one more.
            # 0.4 * (80 + x) / 2 + Final 27 + Homework 30 >= 90  ->  x >= 85, exactly
            SCHEME,
            [g("Exams", "Exam 1", 80), g("Final", "Final", 90), g("Homework", "HW 1", 100)],
            90, "Exams", [],
            "needed", 85.0, ["Exams"],
            id="named component with Grades gets one more",
        ),
        pytest.param(
            # What-if Final 95: 28.5. Exams 34 + 28.5 + 0.3x >= 90  ->  x >= 91.67
            SCHEME, EXAMS_85, 90, None, [g("Final", "Final", 95)],
            "needed", 91.7, ["Homework"],
            id="a what-if on a remaining component",
        ),
        pytest.param(
            # What-if Exam 1 at 100 stands in for the stored 80: Exams 95, 38 points.
            # 38 + 0.6x >= 90  ->  x >= 86.67
            SCHEME, EXAMS_85, 90, None, [g("exams", "exam 1", 100)],
            "needed", 86.7, ["Final", "Homework"],
            id="a what-if in place of a stored Grade",
        ),
        pytest.param(
            # Weights sum to 90%, used as stored: 0.9x >= 90  ->  x >= 100
            [Component(name="Exams", weight=0.5), Component(name="Homework", weight=0.4)],
            [], 90, None, [],
            "needed", 100.0, ["Exams", "Homework"],
            id="weights not adding up to 100",
        ),
        pytest.param(
            # Exams 34 + Homework 24 + 0.3 * 100 = 88 < 90
            SCHEME, [*EXAMS_85, g("Homework", "HW 1", 80)], 90, None, [],
            "not_reachable", None, ["Final"],
            id="not reachable",
        ),
        pytest.param(
            # Exams 40 + Homework 30 + 0.3 * 0 = 70 >= 60
            SCHEME, [g("Exams", "Exam 1", 100), g("Homework", "HW 1", 100)], 60, "Final", [],
            "already_secured", None, ["Final"],
            id="already secured",
        ),
    ],
)  # fmt: skip
def test_needed_score(
    components: list[Component],
    grades: list[Grade],
    target: float,
    component: str | None,
    what_ifs: list[Grade],
    status: str,
    percent: float | None,
    solved: list[str],
) -> None:
    needed = needed_score(components, grades, target, component, what_ifs)

    assert (needed.status, needed.percent, needed.solved) == (status, percent, solved)


def test_not_reachable_reports_the_best_possible() -> None:
    # Exams 34 + Homework 24 + Final 30 at most
    needed = needed_score(SCHEME, [*EXAMS_85, g("Homework", "HW 1", 80)], 90)

    assert needed.best == pytest.approx(88)


def test_with_everything_graded_the_course_percent_stands() -> None:
    # 0.4 * 85 + 0.3 * 70 + 0.3 * 90 = 34 + 21 + 27 = 82
    grades = [*EXAMS_85, g("Final", "Final", 70), g("Homework", "HW 1", 90)]

    short = needed_score(SCHEME, grades, target=90)
    met = needed_score(SCHEME, grades, target=80)

    assert (short.status, short.solved) == ("not_reachable", [])
    assert short.best == pytest.approx(82)
    assert (met.status, met.solved) == ("already_secured", [])
    assert met.worst == pytest.approx(82)


def test_a_named_component_the_scheme_lacks_is_refused() -> None:
    with pytest.raises(ValueError, match="'Labs' is not one of the components"):
        needed_score(SCHEME, [], 90, component="Labs")


# Grading Rules (#58): the course percent the scorer gives, worked by hand.

QUIZZES = [Component(name="Quizzes", weight=1.0)]
MIDTERMS = [
    Component(name="Midterm 1", weight=0.25),
    Component(name="Midterm 2", weight=0.25),
    Component(name="Final", weight=0.5),
]
FINAL_FOR_A_MIDTERM = ReplaceLowest(
    kind="replace_lowest", source="Final", targets=["Midterm 1", "Midterm 2"], only_if_higher=True
)
TWELVE_QUIZZES = [g("Quizzes", f"Quiz {n}", score) for n, score in enumerate(
    [50, 60, 70, 80, 90, 100, 100, 90, 80, 70, 60, 50], start=1
)]  # fmt: skip


@pytest.mark.parametrize(
    ("components", "grades", "rules", "expected"),
    [
        pytest.param(
            # Sum 900; the 2 lowest (50, 50) dropped: 800 / 10 = 80
            QUIZZES, TWELVE_QUIZZES, [DropLowest(kind="drop_lowest", component="Quizzes", n=2)],
            80,
            id="drop the 2 lowest of 12 quizzes",
        ),
        pytest.param(
            # 2 Grades are not more than the 2 it drops: both count, (40 + 80) / 2 = 60
            QUIZZES, [g("Quizzes", "Quiz 1", 40), g("Quizzes", "Quiz 2", 80)],
            [DropLowest(kind="drop_lowest", component="Quizzes", n=2)],
            60,
            id="drop 2 with only 2 Grades so far drops nothing",
        ),
        pytest.param(
            # 3 Grades: the 2 lowest dropped, 90 is left
            QUIZZES,
            [g("Quizzes", "Quiz 1", 40), g("Quizzes", "Quiz 2", 90), g("Quizzes", "Quiz 3", 60)],
            [DropLowest(kind="drop_lowest", component="Quizzes", n=2)],
            90,
            id="drop 2 with 3 Grades keeps the best",
        ),
        pytest.param(
            # The best 10 of 12 are the 12 less 50 and 50: 800 / 10 = 80
            QUIZZES, TWELVE_QUIZZES, [KeepBest(kind="keep_best", component="Quizzes", n=10)],
            80,
            id="best 10 of 12",
        ),
        pytest.param(
            # 3 Grades are fewer than the 10 kept: all count, (40 + 90 + 60) / 3 = 63.33
            QUIZZES,
            [g("Quizzes", "Quiz 1", 40), g("Quizzes", "Quiz 2", 90), g("Quizzes", "Quiz 3", 60)],
            [KeepBest(kind="keep_best", component="Quizzes", n=10)],
            63.3333,
            id="best 10 with only 3 Grades so far",
        ),
        pytest.param(
            # Homework (110 + 100) / 2 = 105, capped at 100: 30. Exams 34. Final 0. 64
            SCHEME, [*EXAMS_85, g("Homework", "HW 1", 11, 10), g("Homework", "HW 2", 100)],
            [Cap(kind="cap", component="Homework", max_percent=100)],
            64,
            id="a component cap",
        ),
        pytest.param(
            # Exams 120 (48) + Final 100 (30) + Homework 100 (30) = 108, capped at 100
            SCHEME,
            [g("Exams", "Exam 1", 120), g("Final", "Final", 100), g("Homework", "HW 1", 100)],
            [Cap(kind="cap", component=None, max_percent=100)],
            100,
            id="a course cap",
        ),
        pytest.param(
            # Exams 34 + Final 27 (90) + Homework 30 = 91, plus 3 bonus points: 94
            SCHEME, [*EXAMS_85, g("Final", "Final", 90), g("Homework", "HW 1", 100)],
            [Bonus(kind="bonus", points=3, cap=100)],
            94,
            id="a bonus under its cap",
        ),
        pytest.param(
            # Exams 40 + Final 28.5 (95) + Homework 30 = 98.5, plus 3 is 101.5, capped at 100
            SCHEME,
            [g("Exams", "Exam 1", 100), g("Final", "Final", 95), g("Homework", "HW 1", 100)],
            [Bonus(kind="bonus", points=3, cap=100)],
            100,
            id="a bonus held to its cap",
        ),
        pytest.param(
            # Over its cap already (Exams 120: 48 + 30 + 30 = 108), the bonus adds nothing and
            # takes nothing away
            SCHEME,
            [g("Exams", "Exam 1", 120), g("Final", "Final", 100), g("Homework", "HW 1", 100)],
            [Bonus(kind="bonus", points=3, cap=100)],
            108,
            id="a bonus never lowers the grade",
        ),
        pytest.param(
            # The final (80) is higher than Midterm 1 (60), so it counts for it:
            # 0.25 * 80 + 0.25 * 90 + 0.5 * 80 = 20 + 22.5 + 40 = 82.5
            MIDTERMS,
            [g("Midterm 1", "Midterm 1", 60), g("Midterm 2", "Midterm 2", 90),
             g("Final", "Final", 80)],
            [FINAL_FOR_A_MIDTERM],
            82.5,
            id="the final replaces the lowest midterm if higher",
        ),
        pytest.param(
            # The final (50) is lower than both midterms: 15 + 22.5 + 25 = 62.5
            MIDTERMS,
            [g("Midterm 1", "Midterm 1", 60), g("Midterm 2", "Midterm 2", 90),
             g("Final", "Final", 50)],
            [FINAL_FOR_A_MIDTERM],
            62.5,
            id="a lower final replaces no midterm",
        ),
        pytest.param(
            # Always: the final (40) replaces the lowest exam (50) though lower. Exams 70, 40, 80
            # average 63.33: 25.33. Final 12, Homework 30. 67.33 (68.67 without the rule)
            SCHEME,
            [g("Exams", "Exam 1", 70), g("Exams", "Exam 2", 50), g("Exams", "Exam 3", 80),
             g("Final", "Final", 40), g("Homework", "HW 1", 100)],
            [ReplaceLowest(kind="replace_lowest", source="Final", targets=["Exams"],
                           only_if_higher=False)],
            67.3333,
            id="the final replaces the lowest exam always",
        ),
        pytest.param(
            # The final (90) replaces the lowest exam (60): 90, 70, 80; then the lowest (70) is
            # dropped: 90, 80 average 85, 34. Final 27, Homework 30. 91
            SCHEME,
            [g("Exams", "Exam 1", 60), g("Exams", "Exam 2", 70), g("Exams", "Exam 3", 80),
             g("Final", "Final", 90), g("Homework", "HW 1", 100)],
            [ReplaceLowest(kind="replace_lowest", source="Final", targets=["Exams"],
                           only_if_higher=True),
             DropLowest(kind="drop_lowest", component="Exams", n=1)],
            91,
            id="a replacement then a drop",
        ),
    ],
)  # fmt: skip
def test_course_percent_with_rules(
    components: list[Component], grades: list[Grade], rules: list[GradingRule], expected: float
) -> None:
    assert course_percent(components, grades, rules) == pytest.approx(expected)


SCALE = [ScaleLetter(letter="B", min_percent=83), ScaleLetter(letter="C", min_percent=73)]


def final_at_least_60(consequence: str) -> Minimum:
    return Minimum(kind="minimum", component="Final", percent=60, consequence=consequence)


@pytest.mark.parametrize(
    ("final", "consequence", "expected"),
    [
        # Exams 34 + Final 0.3 * 50 = 15 + Homework 30 = 79, but under 60 on the final fails
        pytest.param(50, "fail", 0, id="short of a minimum that fails"),
        # 34 + 18 + 30 = 82: exactly 60 meets it
        pytest.param(60, "fail", 82, id="a minimum met"),
        # 79 is held to C's cutoff, 73
        pytest.param(50, "C", 73, id="short of a minimum that caps the letter"),
        # 34 + 0.3 * 70 = 21 + 30 = 85: met, so the B stands
        pytest.param(70, "C", 85, id="a letter cap not triggered"),
    ],
)
def test_a_minimum(final: float, consequence: str, expected: float) -> None:
    grades = [*EXAMS_85, g("Final", "Final", final), g("Homework", "HW 1", 100)]

    score = course_percent(SCHEME, grades, [final_at_least_60(consequence)], SCALE)

    assert score == pytest.approx(expected)


def test_a_minimum_capping_a_letter_the_scale_lacks_asks_for_its_cutoff() -> None:
    grades = [*EXAMS_85, g("Final", "Final", 50), g("Homework", "HW 1", 100)]

    with pytest.raises(MissingCutoff) as raised:
        course_percent(SCHEME, grades, [final_at_least_60("D")], SCALE)

    assert raised.value.letter == "D"


def test_the_needed_final_also_lifts_the_midterm_it_replaces() -> None:
    # Midterms 60 and 90, the final x. Without the rule 15 + 22.5 + 0.5x >= 85 needs x >= 95.
    # With it the final counts for Midterm 1 too: 0.25x + 22.5 + 0.5x >= 85  ->  x >= 83.33
    grades = [g("Midterm 1", "Midterm 1", 60), g("Midterm 2", "Midterm 2", 90)]

    without = needed_score(MIDTERMS, grades, 85, "Final")
    needed = needed_score(MIDTERMS, grades, 85, "Final", rules=[FINAL_FOR_A_MIDTERM])

    assert without.percent == 95.0
    assert (needed.status, needed.percent, needed.solved) == ("needed", 83.4, ["Final"])


def test_a_minimum_on_the_remaining_final_is_needed_whatever_the_target() -> None:
    # Exams 34 + Homework 30 + 0.3x >= 70 needs only x >= 20, but under 60 fails the course
    grades = [*EXAMS_85, g("Homework", "HW 1", 100)]

    needed = needed_score(SCHEME, grades, 70, rules=[final_at_least_60("fail")], scale=SCALE)

    assert (needed.status, needed.percent) == ("needed", 60.0)


def test_the_final_replaces_the_midterm_it_helps_most() -> None:
    # Midterm 1 (10%) is the lowest at 60, but the final (80) for it adds 0.1 * 20 = 2 points,
    # and for Midterm 2 (40%, 61) adds 0.4 * 19 = 7.6. So Midterm 2: 6 + 32 + 40 = 78. Taking
    # the lowest would give 8 + 24.4 + 40 = 72.4, less than with Midterm 2 at 59 (78), so the
    # course percent would fall as a score rises.
    components = [
        Component(name="Midterm 1", weight=0.1),
        Component(name="Midterm 2", weight=0.4),
        Component(name="Final", weight=0.5),
    ]
    grades = [g("Midterm 1", "Midterm 1", 60), g("Midterm 2", "Midterm 2", 61),
              g("Final", "Final", 80)]  # fmt: skip

    assert course_percent(components, grades, [FINAL_FOR_A_MIDTERM]) == pytest.approx(78)


def test_two_caps_on_a_component_hold_it_to_the_lower() -> None:
    # Homework 100 held to 90: 27. Exams 34. 61
    caps = [Cap(kind="cap", component="Homework", max_percent=m) for m in (90, 95)]

    assert course_percent(SCHEME, [*EXAMS_85, g("Homework", "HW 1", 100)], caps) == 61
