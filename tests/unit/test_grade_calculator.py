"""The grade calculator (#57): what the owner needs, from weights, Grades and What-ifs.

Every expected answer is worked by hand in the case's comment. The scheme is Exams 40%,
Final 30%, Homework 30% unless a case says otherwise.
"""

import pytest

from app.grading.calculator import Grade, needed_score
from app.grading.scheme import Component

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
