"""The tool-call eval's scorer: argument matching and the two metrics (#69).

Argument matching: datetimes equal after normalising the timezone (a model's own words such as
"Thursday 7pm" are resolved the way the tools resolve them, at the eval's frozen clock), strings
match case-insensitively by containment of the expected value, other scalars must be equal, and
arguments the dataset doesn't list are ignored. Expected values come from the spec and from
hand-worked dates: the frozen clock is Tue Oct 20 2026, 10:00 America/Chicago (CDT, UTC-5).
"""

from typing import Any

import pytest

from evals.tool_calls.scoring import Prediction, ToolCall, args_match, score


@pytest.mark.parametrize(
    ("expected", "predicted"),
    [
        # timezone normalisation
        ({"start": "2026-10-22T19:00"}, {"start": "2026-10-22T19:00"}),
        ({"start": "2026-10-22T19:00"}, {"start": "2026-10-23T00:00:00+00:00"}),
        ({"start": "2026-10-22T19:00-05:00"}, {"start": "2026-10-22T20:00-04:00"}),
        ({"start": "2026-10-22T19:00"}, {"start": "Thursday 7pm"}),
        ({"start": "2026-10-21T15:00"}, {"start": "tomorrow 3pm"}),
        ({"due": "2026-10-23"}, {"due": "Friday"}),
        ({"due": "2026-10-23"}, {"due": "2026-10-23"}),
        # case-insensitive containment of the expected value
        ({"title": "study"}, {"title": "CS 429 Study Session"}),
        ({"course_code": "cs 429"}, {"course_code": "CS 429"}),
        ({"query": "Dentist"}, {"query": "dentist"}),
        # other scalars equal
        ({"score": 42}, {"score": 42.0}),
        ({"max_score": 50}, {"max_score": 50}),
        ({"allow_conflicts": False}, {"allow_conflicts": False}),
        # arguments the dataset doesn't list are ignored
        ({}, {"title": "anything", "start": "whenever"}),
        ({"title": "gym"}, {"title": "Gym", "location": "Gregory", "allow_conflicts": True}),
        # an expected null means the argument is left out (or null)
        ({"end": None}, {"title": "Gym"}),
        ({"end": None}, {"end": None}),
    ],
)
def test_arguments_that_match(expected: dict[str, Any], predicted: dict[str, Any]) -> None:
    assert args_match(expected, predicted)


@pytest.mark.parametrize(
    ("expected", "predicted"),
    [
        # timezone normalisation: a different instant is a different datetime
        ({"start": "2026-10-22T19:00"}, {"start": "2026-10-22T19:00:00+00:00"}),
        ({"start": "2026-10-22T19:00"}, {"start": "Thursday 8pm"}),
        ({"start": "2026-10-22T19:00"}, {"start": "Wednesday 7pm"}),
        ({"start": "2026-10-22T19:00"}, {"start": "not a time"}),
        ({"due": "2026-10-23"}, {"due": "Saturday"}),
        # containment goes one way: the prediction must contain the expected value
        ({"title": "CS 429 study session"}, {"title": "study"}),
        ({"course_code": "CS 429"}, {"course_code": "CS 439"}),
        # other scalars equal
        ({"score": 42}, {"score": 41}),
        ({"allow_conflicts": False}, {"allow_conflicts": True}),
        ({"score": 1}, {"score": True}),
        # a listed argument that is missing
        ({"title": "gym"}, {}),
        ({"title": "gym"}, {"title": None}),
        # an expected null when the model gave a value
        ({"end": None}, {"end": "Thursday 9pm"}),
        # a string expected, something else given
        ({"title": "42"}, {"title": 42}),
    ],
)
def test_arguments_that_do_not_match(expected: dict[str, Any], predicted: dict[str, Any]) -> None:
    assert not args_match(expected, predicted)


def _prediction(*calls: tuple[str, dict[str, Any]]) -> Prediction:
    return Prediction(calls=[ToolCall(name, args) for name, args in calls])


def test_score_counts_correct_tools_and_correct_arguments() -> None:
    labels: list[dict[str, Any]] = [
        {"id": "a", "tool": "create_event", "args": {"title": "gym"}},  # both right
        {"id": "b", "tool": "get_deadlines", "args": {"course_code": "CS 429"}},  # wrong args
        {"id": "c", "tool": "confirm_action", "args": {}},  # wrong tool
        {"id": "d", "tool": None, "args": {}},  # no tool expected, none called: both right
    ]
    predictions = {
        "a": _prediction(("create_event", {"title": "Gym", "start": "Thursday 7pm"})),
        "b": _prediction(("get_deadlines", {"course_code": "M 408D"})),
        "c": _prediction(("cancel_action", {})),
        "d": _prediction(),
    }
    result = score(labels, predictions)
    assert result.items == 4
    assert result.correct_tool == 3
    assert result.correct_args == 2
    assert result.tool_accuracy == 0.75
    assert result.args_accuracy == 0.5
    assert [(i.id, i.correct_tool, i.correct_args) for i in result.per_item] == [
        ("a", True, True),
        ("b", True, False),
        ("c", False, False),
        ("d", True, True),
    ]


def test_any_call_in_the_first_response_can_be_the_expected_one() -> None:
    labels: list[dict[str, Any]] = [
        {"id": "a", "tool": "get_deadlines", "args": {"course_code": "CS 429"}},
    ]
    predictions = {
        "a": _prediction(
            ("list_events", {"when": "today"}),
            ("get_deadlines", {"course_code": "M 408D"}),
            ("get_deadlines", {"course_code": "CS 429"}),
        )
    }
    result = score(labels, predictions)
    assert (result.correct_tool, result.correct_args) == (1, 1)


def test_a_tool_call_when_none_was_expected_is_wrong() -> None:
    labels: list[dict[str, Any]] = [{"id": "a", "tool": None, "args": {}}]
    result = score(labels, {"a": _prediction(("create_event", {"title": "gym"}))})
    assert (result.correct_tool, result.correct_args) == (0, 0)


def test_an_item_without_a_prediction_is_wrong() -> None:
    """A run that failed before the model answered has no prediction; it still counts."""
    labels: list[dict[str, Any]] = [{"id": "a", "tool": "create_event", "args": {}}]
    result = score(labels, {})
    assert (result.items, result.correct_tool, result.correct_args) == (1, 0, 0)


def test_no_items_scores_zero() -> None:
    result = score([], {})
    assert (result.items, result.tool_accuracy, result.args_accuracy) == (0, 0.0, 0.0)


# Nested arguments (grading components, letter scales, what-ifs, a Pending Action's payload)
# follow the same rules one level down: an object matches when every key the label lists matches,
# and a list matches a list of the same length whose items pair up one to one, in any order.
@pytest.mark.parametrize(
    ("expected", "predicted"),
    [
        (
            {"payload": {"event_id": "evt-gym"}},
            {"payload": {"event_id": "evt-gym", "note": "ignored"}},
        ),
        (
            {"payload": {"start": "2026-10-22T20:00"}},
            {"payload": {"event_id": "evt-x", "start": "Thursday 8pm"}},
        ),
        (
            {"components": [{"name": "labs", "weight": 0.3}, {"name": "exams", "weight": 0.7}]},
            {"components": [{"name": "Exams", "weight": 0.7}, {"name": "Labs", "weight": 0.3}]},
        ),
        ({"deadline_ids": ["abc"]}, {"deadline_ids": ["abc"]}),
        ({"what_ifs": [{"score": 90}]}, {"what_ifs": [{"component": "Final", "score": 90}]}),
        ({"payload": {}}, {"payload": {"anything": 1}}),
    ],
)
def test_nested_arguments_that_match(expected: dict[str, Any], predicted: dict[str, Any]) -> None:
    assert args_match(expected, predicted)


@pytest.mark.parametrize(
    ("expected", "predicted"),
    [
        ({"payload": {"event_id": "evt-gym"}}, {"payload": {"event_id": "evt-dentist"}}),
        ({"payload": {"event_id": "evt-gym"}}, {"payload": "evt-gym"}),
        (
            {"components": [{"name": "labs", "weight": 0.3}, {"name": "exams", "weight": 0.7}]},
            {"components": [{"name": "Labs", "weight": 0.3}]},
        ),
        (
            {"components": [{"name": "labs", "weight": 0.3}, {"name": "exams", "weight": 0.7}]},
            {"components": [{"name": "Labs", "weight": 0.3}, {"name": "Exams", "weight": 0.6}]},
        ),
        # one to one: one predicted item cannot stand for two expected ones
        (
            {"letters": [{"letter": "A"}, {"letter": "A"}]},
            {"letters": [{"letter": "A"}, {"letter": "B"}]},
        ),
        ({"deadline_ids": ["abc"]}, {"deadline_ids": "abc"}),
    ],
)
def test_nested_arguments_that_do_not_match(
    expected: dict[str, Any], predicted: dict[str, Any]
) -> None:
    assert not args_match(expected, predicted)


def test_score_breaks_the_counts_down_by_expected_tool() -> None:
    """For before-and-after comparisons (#61): which tools got better or worse."""
    labels: list[dict[str, Any]] = [
        {"id": "a", "tool": "get_deadlines", "args": {"course_code": "CS 429"}},
        {"id": "b", "tool": "get_deadlines", "args": {"course_code": "CS 429"}},
        {"id": "c", "tool": "confirm_action", "args": {}},
        {"id": "d", "tool": None, "args": {}},
    ]
    predictions = {
        "a": _prediction(("get_deadlines", {"course_code": "CS 429"})),
        "b": _prediction(("get_deadlines", {"course_code": "M 408D"})),
        "c": _prediction(("cancel_action", {})),
        "d": _prediction(),
    }
    by_tool = score(labels, predictions).by_tool
    assert {tool: (t.items, t.correct_tool, t.correct_args) for tool, t in by_tool.items()} == {
        "get_deadlines": (2, 2, 1),
        "confirm_action": (1, 0, 0),
        None: (1, 1, 1),
    }
