"""Grades by text and "what do I need?" (#57).

The worker seam, as in ``test_worker_grading_scheme.py``: a text message goes in, the real
``process_message`` job runs against real Postgres and Redis, and the scripted model calls the
tool. What is checked is the tool result the model is given (the reply is written from it) and the
stored Grades.
"""

import uuid
from itertools import count
from typing import Any

import httpx
import pytest
from sqlalchemy import Engine, text

from tests.fakes import ScriptedAnthropic
from tests.integration.test_worker_grading_scheme import ask
from tests.integration.test_worker_whats_due import course
from tests.support import SEND_URL, send_ok

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner", "calendar")]


@pytest.fixture(autouse=True)
def send(graph: Any) -> Any:
    replies = (send_ok(f"wamid.OUT{n}") for n in count(1))
    return graph.post(SEND_URL).mock(side_effect=lambda request: next(replies))


@pytest.fixture
async def cs429(
    calendar: Any,
    send: Any,
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
) -> None:
    """CS 429: Exams 40%, Final 30%, Quizzes 30%; A- at 90 and B+ at 87, no plain A."""
    course(db, linked_owner, "CS 429")
    scheme = {
        "course_code": "CS 429",
        "components": [
            {"name": "Exams", "weight": 0.4},
            {"name": "Final", "weight": 0.3},
            {"name": "Quizzes", "weight": 0.3},
        ],
    }
    scale = {
        "course_code": "CS 429",
        "letters": [{"letter": "A-", "min_percent": 90}, {"letter": "B+", "min_percent": 87}],
    }
    for tool, tool_input in [("set_grading_scheme", scheme), ("set_grading_scale", scale)]:
        _, is_error = await ask(client, db, worker_ctx, model, "set up", tool, tool_input)
        assert not is_error


def stored_grades(db: Engine) -> list[tuple[str, str, float, float]]:
    with db.connect() as conn:
        return [
            (r.name, r.label, r.score, r.max_score)
            for r in conn.execute(
                text(
                    "SELECT c.name, g.label, g.score, g.max_score FROM grades g "
                    "JOIN grading_components c ON c.id = g.component_id "
                    "ORDER BY c.position, g.label"
                )
            )
        ]


async def record(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    component: str,
    label: str,
    score: float,
    max_score: float,
) -> dict[str, Any]:
    result, is_error = await ask(
        client, db, worker_ctx, model, f"got {score}/{max_score} on {label} in CS 429",
        "record_grade",
        {
            "course_code": "CS 429", "component": component, "label": label,
            "score": score, "max_score": max_score,
        },
    )  # fmt: skip
    assert not is_error, result
    return result


@pytest.mark.usefixtures("cs429")
async def test_a_reported_grade_is_stored_and_echoed(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], model: ScriptedAnthropic
) -> None:
    result = await record(client, db, worker_ctx, model, "quizzes", "Quiz 3", 42, 50)

    assert result == {
        "course": "CS 429 (Fall 2026)",
        "recorded": {"component": "Quizzes", "label": "Quiz 3", "score": 42.0,
                     "max_score": 50.0, "percent": "84%"},
        "replaced": None,
    }  # fmt: skip
    assert stored_grades(db) == [("Quizzes", "Quiz 3", 42.0, 50.0)]


@pytest.mark.usefixtures("cs429")
async def test_reporting_the_same_label_again_overwrites_the_grade(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], model: ScriptedAnthropic
) -> None:
    await record(client, db, worker_ctx, model, "Quizzes", "Quiz 3", 42, 50)

    result = await record(client, db, worker_ctx, model, "Quizzes", "quiz 3", 45, 50)

    assert result["recorded"]["score"] == 45.0
    assert result["replaced"] == {"component": "Quizzes", "label": "Quiz 3", "score": 42.0,
                                  "max_score": 50.0, "percent": "84%"}  # fmt: skip
    assert stored_grades(db) == [("Quizzes", "quiz 3", 45.0, 50.0)]


@pytest.mark.usefixtures("cs429")
async def test_remove_grade_deletes_it(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], model: ScriptedAnthropic
) -> None:
    await record(client, db, worker_ctx, model, "Quizzes", "Quiz 3", 42, 50)
    await record(client, db, worker_ctx, model, "Quizzes", "Quiz 4", 50, 50)

    result, is_error = await ask(
        client, db, worker_ctx, model, "delete quiz 3 in CS 429, that was a mistake",
        "remove_grade", {"course_code": "CS 429", "component": "Quizzes", "label": "QUIZ 3"},
    )  # fmt: skip

    assert not is_error
    assert result["removed"]["label"] == "Quiz 3"
    assert stored_grades(db) == [("Quizzes", "Quiz 4", 50.0, 50.0)]


@pytest.mark.usefixtures("cs429")
async def test_a_grade_for_a_component_the_course_lacks_is_refused(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], model: ScriptedAnthropic
) -> None:
    result, is_error = await ask(
        client, db, worker_ctx, model, "got 9/10 on lab 1 in CS 429", "record_grade",
        {"course_code": "CS 429", "component": "Labs", "label": "Lab 1", "score": 9,
         "max_score": 10},
    )  # fmt: skip

    assert is_error
    assert result["error"] == (
        "CS 429 (Fall 2026) has no component 'Labs'; its components are Exams, Final, Quizzes. "
        "Ask the user which one they mean."
    )
    assert stored_grades(db) == []


async def needed(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    tool_input: dict[str, Any],
    body: str = "What do I need on the final to get an A- in CS 429?",
) -> dict[str, Any]:
    result, is_error = await ask(
        client, db, worker_ctx, model, body, "calculate_needed_score",
        {"course_code": "CS 429", **tool_input},
    )  # fmt: skip
    assert not is_error, result
    return result


@pytest.mark.usefixtures("cs429")
async def test_what_do_i_need_on_the_final_answers_from_python(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], model: ScriptedAnthropic
) -> None:
    # Exams 85 (34 points) and Quizzes 100 (30): 64 + 0.3x >= 90  ->  x >= 86.67
    await record(client, db, worker_ctx, model, "Exams", "Exam 1", 80, 100)
    await record(client, db, worker_ctx, model, "Exams", "Exam 2", 90, 100)
    await record(client, db, worker_ctx, model, "Quizzes", "Quiz 1", 50, 50)

    result = await needed(client, db, worker_ctx, model, {"target": "A-", "component": "Final"})

    assert result == {
        "course": "CS 429 (Fall 2026)",
        "target": "A- (90%)",
        "status": "needed",
        "answer": "To reach A- (90%) in CS 429 (Fall 2026) you need 86.7% on Final.",
    }


@pytest.mark.usefixtures("cs429")
async def test_a_letter_the_scale_lacks_is_asked_for_then_answered(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], model: ScriptedAnthropic
) -> None:
    await record(client, db, worker_ctx, model, "Exams", "Exam 1", 100, 100)

    asked = await needed(client, db, worker_ctx, model, {"target": "A"}, "what do I need for an A?")

    assert asked["needs_cutoff"] == "A"
    assert "status" not in asked
    assert asked["message"].startswith(
        "The CS 429 (Fall 2026) grading scale has no cutoff for A. Ask the user"
    )
    _, is_error = await ask(
        client, db, worker_ctx, model, "an A is 93", "set_grading_scale",
        {"course_code": "CS 429", "letters": [{"letter": "A", "min_percent": 93},
         {"letter": "A-", "min_percent": 90}, {"letter": "B+", "min_percent": 87}]},
    )  # fmt: skip
    assert not is_error

    # Exams 40 + 0.6x >= 93  ->  x >= 88.33
    answered = await needed(client, db, worker_ctx, model, {"target": "A"})

    assert answered["answer"] == (
        "To reach A (93%) in CS 429 (Fall 2026) you need 88.4% on average across the remaining "
        "Final, Quizzes."
    )


@pytest.mark.usefixtures("cs429")
async def test_what_ifs_count_but_leave_the_grades_unchanged(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], model: ScriptedAnthropic
) -> None:
    await record(client, db, worker_ctx, model, "Exams", "Exam 1", 80, 100)
    before = stored_grades(db)

    # What-if Exam 1 at 100 (in place of 80) and Final 90: 40 + 27 + 0.3x >= 87  ->  x >= 66.67
    result = await needed(
        client, db, worker_ctx, model,
        {"target": "87%", "what_ifs": [
            {"component": "exams", "label": "exam 1", "score": 100, "max_score": 100},
            {"component": "Final", "score": 90, "max_score": 100},
        ]},
        "what would I need on quizzes for 87 if I'd got 100 on exam 1 and get 90 on the final?",
    )  # fmt: skip

    assert result["answer"] == "To reach 87% in CS 429 (Fall 2026) you need 66.7% on Quizzes."
    assert result["what_ifs_counted"] == ["Exams exam 1: 100/100", "Final what-if 1: 90/100"]
    assert stored_grades(db) == before


@pytest.mark.usefixtures("cs429")
async def test_not_reachable_and_already_secured(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], model: ScriptedAnthropic
) -> None:
    # Exams 20 (8 points), Quizzes 0: at most 8 + 0 + 30 = 38 with 100% on the final
    await record(client, db, worker_ctx, model, "Exams", "Exam 1", 20, 100)
    await record(client, db, worker_ctx, model, "Quizzes", "Quiz 1", 0, 10)

    short = await needed(client, db, worker_ctx, model, {"target": "B+", "component": "final"})
    secured = await needed(client, db, worker_ctx, model, {"target": "5", "component": "final"})

    assert (short["status"], short["answer"]) == (
        "not_reachable",
        "B+ (87%) is not reachable in CS 429 (Fall 2026): even 100% on Final gives 38%.",
    )
    assert (secured["status"], secured["answer"]) == (
        "already_secured",
        "5% in CS 429 (Fall 2026) is already secured: even 0% on Final gives 8%.",
    )


async def test_weights_that_do_not_add_up_are_mentioned(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
) -> None:
    course(db, linked_owner, "CS 429")
    components = [{"name": "Exams", "weight": 0.5}, {"name": "Homework", "weight": 0.4}]
    scheme = {"course_code": "CS 429", "components": components}
    await ask(client, db, worker_ctx, model, "set up", "set_grading_scheme", scheme)

    # 0.9x >= 45  ->  x >= 50
    result = await needed(client, db, worker_ctx, model, {"target": "45"}, "what for 45%?")

    assert result["answer"] == (
        "To reach 45% in CS 429 (Fall 2026) you need 50% on average across the remaining "
        "Exams, Homework."
    )
    assert result["weights_note"] == "The weights add up to 90%, not 100%. Please check them."


@pytest.mark.usefixtures("cs429")
async def test_a_named_component_says_what_the_other_remaining_work_needs(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], model: ScriptedAnthropic
) -> None:
    await record(client, db, worker_ctx, model, "Exams", "Exam 1", 85, 100)

    # Exams 34 + 0.6x >= 87  ->  x >= 88.33
    result = await needed(client, db, worker_ctx, model, {"target": "B+", "component": "Final"})

    assert result["answer"] == (
        "To reach B+ (87%) in CS 429 (Fall 2026) you need 88.4% on Final (and the same on the "
        "remaining Quizzes)."
    )


async def test_the_rules_apply_and_an_uncomputed_one_is_quoted_at_the_end(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
) -> None:
    course(db, linked_owner, "CS 429")
    scheme = {
        "course_code": "CS 429",
        "components": [{"name": "Exams", "weight": 0.5}, {"name": "Quizzes", "weight": 0.4}],
        "rules": [
            {"kind": "drop_lowest", "component": "Quizzes", "n": 1},
            {"kind": "uncomputed", "source_text": "Attendance can raise a borderline grade."},
        ],
    }
    await ask(client, db, worker_ctx, model, "set up", "set_grading_scheme", scheme)
    await record(client, db, worker_ctx, model, "Quizzes", "Quiz 1", 40, 100)
    await record(client, db, worker_ctx, model, "Quizzes", "Quiz 2", 80, 100)

    # Quiz 1 dropped: Quizzes 80, 32 points. 32 + 0.5x >= 45  ->  x >= 26 (42 without the drop)
    result = await needed(client, db, worker_ctx, model, {"target": "45"}, "what for 45%?")

    assert result["answer"] == (
        "To reach 45% in CS 429 (Fall 2026) you need 26% on Exams. Note: this course also has a "
        "rule I can't compute: 'Attendance can raise a borderline grade.'"
    )
    assert result["weights_note"] == "The weights add up to 90%, not 100%. Please check them."
    assert "rules_note" not in result


@pytest.mark.usefixtures("cs429")
async def test_a_minimum_capping_a_letter_the_scale_lacks_asks_for_its_cutoff(
    client: httpx.AsyncClient, db: Engine, worker_ctx: dict[str, Any], model: ScriptedAnthropic
) -> None:
    scheme = {
        "course_code": "CS 429",
        "components": [
            {"name": "Exams", "weight": 0.4},
            {"name": "Final", "weight": 0.3},
            {"name": "Quizzes", "weight": 0.3},
        ],
        "rules": [{"kind": "minimum", "component": "Final", "percent": 60, "consequence": "C"}],
    }
    await ask(client, db, worker_ctx, model, "set up", "set_grading_scheme", scheme)
    await record(client, db, worker_ctx, model, "Exams", "Exam 1", 85, 100)
    await record(client, db, worker_ctx, model, "Quizzes", "Quiz 1", 50, 50)

    asked = await needed(client, db, worker_ctx, model, {"target": "B+", "component": "Final"})

    assert asked["needs_cutoff"] == "C"
    assert "status" not in asked
    assert asked["message"].startswith(
        "The CS 429 (Fall 2026) grading scale has no cutoff for C. Ask the user"
    )
    _, is_error = await ask(
        client, db, worker_ctx, model, "a C is 73", "set_grading_scale",
        {"course_code": "CS 429", "letters": [{"letter": "A-", "min_percent": 90},
         {"letter": "B+", "min_percent": 87}, {"letter": "C", "min_percent": 73}]},
    )  # fmt: skip
    assert not is_error

    # Exams 34 + Quizzes 30 + 0.3x >= 87  ->  x >= 76.67, over the minimum of 60
    answered = await needed(client, db, worker_ctx, model, {"target": "B+", "component": "Final"})

    assert answered["answer"] == (
        "To reach B+ (87%) in CS 429 (Fall 2026) you need 76.7% on Final."
    )
