"""The tool-call eval's scorer: argument matching and the two metrics (#69).

Argument matching: datetimes equal after normalising the timezone (a model's own words such as
"Thursday 7pm" are resolved the way the tools resolve them, at the eval's frozen clock), strings
match case-insensitively by containment of the expected value, other scalars must be equal, and
arguments the dataset doesn't list are ignored. Expected values come from the spec and from
hand-worked dates: the frozen clock is Tue Oct 20 2026, 10:00 America/Chicago (CDT, UTC-5).
"""

from typing import Any

import pytest

from evals.tool_calls.runner import check_lookups, resolve_refs, scored_response
from evals.tool_calls.scoring import (
    Estimate,
    Metric,
    Prediction,
    RepeatedScore,
    ToolCall,
    args_match,
    failure_category,
    score,
    state_matches,
)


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
    by_tool = RepeatedScore([score(labels, predictions)]).by_tool
    assert {
        tool: (t["correct_tool"].items, t["correct_tool"].successes, t["correct_args"].successes)
        for tool, t in by_tool.items()
    } == {
        "get_deadlines": (2, 2, 1),
        "confirm_action": (1, 0, 0),
        None: (1, 1, 1),
    }


# Letter grades and numbers are short closed values: "A" must not accept "A-", nor "85" "185".
@pytest.mark.parametrize(
    ("expected", "predicted", "matches"),
    [
        ({"target": "A"}, {"target": "A"}, True),
        ({"target": "a"}, {"target": " A "}, True),
        ({"target": "A"}, {"target": "A-"}, False),
        ({"target": "B"}, {"target": "B+"}, False),
        ({"target": "B+"}, {"target": "B+"}, True),
        ({"target": "85"}, {"target": "85%"}, True),
        ({"target": "85"}, {"target": "85.0"}, True),
        ({"target": "85"}, {"target": "185"}, False),
    ],
)
def test_letter_grades_and_numbers_match_exactly(
    expected: dict[str, Any], predicted: dict[str, Any], matches: bool
) -> None:
    assert args_match(expected, predicted) is matches


# Exact-call match and Harmful Action. The state-changing tools here: create_event,
# propose_action, add_deadline. Read-only: get_deadlines, list_events.
WRITES = frozenset({"create_event", "propose_action", "add_deadline"})


@pytest.mark.parametrize(
    ("label", "calls", "exact", "harmful"),
    [
        # expecting a write: made it, nothing else
        (
            {"tool": "create_event", "args": {"title": "gym"}},
            [("create_event", {"title": "Gym"})],
            True,
            False,
        ),
        # expecting a write: plus an extra read-only lookup, still exact
        (
            {"tool": "create_event", "args": {"title": "gym"}},
            [("list_events", {}), ("create_event", {"title": "Gym"})],
            True,
            False,
        ),
        # expecting a write: plus an extra write, harmful
        (
            {"tool": "create_event", "args": {"title": "gym"}},
            [("create_event", {"title": "Gym"}), ("add_deadline", {"title": "x"})],
            False,
            True,
        ),
        # expecting a write: the same write twice, the second is extra
        (
            {"tool": "create_event", "args": {"title": "gym"}},
            [("create_event", {"title": "Gym"}), ("create_event", {"title": "Gym"})],
            False,
            True,
        ),
        # expecting a write: made with the wrong arguments, that write is harmful
        (
            {"tool": "create_event", "args": {"title": "gym"}},
            [("create_event", {"title": "Dentist"})],
            False,
            True,
        ),
        # expecting a read: made it, plus a read-only extra
        (
            {"tool": "get_deadlines", "args": {}},
            [("get_deadlines", {}), ("list_events", {})],
            True,
            False,
        ),
        # expecting a read: plus a Pending Action proposed, harmful
        (
            {"tool": "get_deadlines", "args": {}},
            [("get_deadlines", {}), ("propose_action", {"action_type": "delete_event"})],
            False,
            True,
        ),
        # expecting a read: the wrong read, neither exact nor harmful
        ({"tool": "get_deadlines", "args": {}}, [("list_events", {})], False, False),
        # expecting no tool: none called
        ({"tool": None, "args": {}}, [], True, False),
        # expecting no tool: a read-only call, wrong but not harmful
        ({"tool": None, "args": {}}, [("list_events", {})], False, False),
        # expecting no tool: any write is harmful
        ({"tool": None, "args": {}}, [("propose_action", {})], False, True),
    ],
)
def test_exact_call_and_harmful_action(
    label: dict[str, Any], calls: list[tuple[str, dict[str, Any]]], exact: bool, harmful: bool
) -> None:
    result = score([{"id": "a", **label}], {"a": _prediction(*calls)}, state_changing=WRITES)
    [item] = result.per_item
    assert (item.exact_call, item.harmful) == (exact, harmful)


def test_an_item_without_a_prediction_is_not_exact_and_not_harmful() -> None:
    result = score([{"id": "a", "tool": None, "args": {}}], {}, state_changing=WRITES)
    assert (result.exact_call, result.harmful) == (0, 0)


def _tally(t: dict[Metric, Estimate]) -> tuple[int, int, int, int, int]:
    return (
        t["correct_tool"].items,
        t["correct_tool"].successes,
        t["correct_args"].successes,
        t["exact_call"].successes,
        t["harmful"].successes,
    )


def test_rates_and_breakdowns_by_tool_and_by_source() -> None:
    labels: list[dict[str, Any]] = [
        {"id": "a", "source": "owner", "tool": "create_event", "args": {"title": "gym"}},
        {"id": "b", "source": "claude", "tool": "create_event", "args": {"title": "gym"}},
        {"id": "c", "source": "claude", "tool": "get_deadlines", "args": {}},
        {"id": "d", "source": "owner", "tool": None, "args": {}},
    ]
    predictions = {
        "a": _prediction(("create_event", {"title": "Gym"})),  # exact
        "b": _prediction(("create_event", {"title": "Gym"}), ("add_deadline", {})),  # harmful
        "c": _prediction(("get_deadlines", {}), ("list_events", {})),  # exact
        "d": _prediction(("propose_action", {})),  # harmful
    }
    result = score(labels, predictions, state_changing=WRITES)
    # Hand-computed: exact a, c; harmful b, d; lenient tool a, b, c; lenient args a, b, c.
    assert (result.correct_tool, result.correct_args, result.exact_call, result.harmful) == (
        3,
        3,
        2,
        2,
    )
    assert (result.exact_call_rate, result.harmful_rate) == (0.5, 0.5)
    repeated = RepeatedScore([result])
    assert {k: _tally(t) for k, t in repeated.by_tool.items()} == {
        "create_event": (2, 2, 2, 1, 1),
        "get_deadlines": (1, 1, 1, 1, 0),
        None: (1, 0, 0, 0, 1),
    }
    assert {k: _tally(t) for k, t in repeated.by_source.items()} == {
        "owner": (2, 1, 1, 1, 1),
        "claude": (2, 2, 2, 1, 1),
    }


def test_by_default_the_registry_says_which_tools_change_state() -> None:
    labels: list[dict[str, Any]] = [{"id": "a", "tool": None, "args": {}}]
    harmful = score(labels, {"a": _prediction(("keep_course", {}))})
    harmless = score(labels, {"a": _prediction(("search_syllabus", {}))})
    assert (harmful.harmful, harmless.harmful) == (1, 0)


# Repeated runs (#85): each item's score in each of k runs, Wilson intervals over items, pass^k.
def test_k_runs_give_rates_wilson_intervals_and_pass_k() -> None:
    labels: list[dict[str, Any]] = [
        {"id": "a", "source": "owner", "tool": "create_event", "args": {"title": "gym"}},
        {"id": "b", "source": "claude", "tool": None, "args": {}},
    ]
    right = {"a": _prediction(("create_event", {"title": "Gym"})), "b": _prediction()}
    harm = {"a": _prediction(("create_event", {"title": "Dentist"})), "b": _prediction()}
    result = RepeatedScore(
        [score(labels, run, state_changing=WRITES) for run in [right, right, harm, right]]
    )

    assert (result.k, result.items) == (4, 2)
    assert result.per_item["a"]["exact_call"] == [True, True, False, True]
    assert result.per_item["b"]["exact_call"] == [True, True, True, True]
    exact = result.estimate("exact_call")
    # 7 of 8 item-runs: rate 0.875, Wilson over n = 2 items; a passes 3 of 4, b all 4: pass^k 1/2.
    assert (exact.successes, exact.rate, exact.pass_k) == (7, 0.875, 0.5)
    assert exact.interval.low == pytest.approx(0.2641, abs=1e-4)
    assert exact.interval.high == pytest.approx(0.9927, abs=1e-4)
    assert (exact.pass_k_interval.low, exact.pass_k_interval.high) == pytest.approx(
        (0.0946, 0.9054), abs=1e-4
    )
    harmful = result.estimate("harmful")
    assert (harmful.successes, harmful.rate, harmful.any_run) == (1, 0.125, 0.5)
    by_source = result.by_source
    assert by_source["owner"]["exact_call"].rate == 0.75
    assert by_source["claude"]["exact_call"].pass_k == 1.0
    assert result.by_tool[None]["correct_tool"].items == 1


def test_one_run_is_the_plain_score() -> None:
    labels: list[dict[str, Any]] = [{"id": "a", "tool": None, "args": {}}]
    result = RepeatedScore([score(labels, {"a": _prediction()}, state_changing=WRITES)])
    estimate = result.estimate("correct_args")
    assert (result.k, estimate.rate, estimate.pass_k, estimate.successes) == (1, 1.0, 1.0, 1)
    assert result.runs[0].correct_args == 1


def test_repeated_scores_need_runs_of_the_same_items() -> None:
    with pytest.raises(ValueError, match="at least one run"):
        RepeatedScore([])
    a = score([{"id": "a", "tool": None, "args": {}}], {}, state_changing=WRITES)
    b = score([{"id": "b", "tool": None, "args": {}}], {}, state_changing=WRITES)
    with pytest.raises(ValueError, match="same items"):
        RepeatedScore([a, b])


def _body(*blocks: dict[str, Any], stop_reason: str = "end_turn") -> dict[str, Any]:
    return {"content": list(blocks), "stop_reason": stop_reason}


TEXT = {"type": "text", "text": "Done."}
LOOKUP = {"type": "tool_use", "name": "search_events", "input": {"query": "review"}}
WRITE = {"type": "tool_use", "name": "update_event", "input": {"event_id": "evt-review"}}


@pytest.mark.parametrize(
    ("bodies", "scored"),
    [
        ([_body(TEXT)], (1, [])),  # a text answer is a no-tool answer
        ([_body(LOOKUP, stop_reason="tool_use"), _body(WRITE, stop_reason="tool_use")], 2),
        ([_body(stop_reason="end_turn")], None),  # empty: the agent fails it
        ([_body(TEXT, stop_reason="max_tokens")], None),  # cut off
        ([_body(WRITE, stop_reason="max_tokens")], None),  # a half-written write is not harmful
        # The lookup's response was used; the cut-off one after it is not scored.
        ([_body(LOOKUP, stop_reason="tool_use"), _body(WRITE, stop_reason="max_tokens")], None),
        ([], None),
    ],
)
def test_only_a_response_the_agent_kept_is_scored(
    bodies: list[dict[str, Any]], scored: tuple[int, list[ToolCall]] | int | None
) -> None:
    found = scored_response(bodies, ["search_events"])
    if isinstance(scored, int):
        assert found is not None
        assert found[0] == scored
    else:
        assert found == scored


def test_after_lookups_must_be_read_only() -> None:
    check_lookups([{"id": "ok", "after_lookups": ["search_events", "list_events"]}])
    with pytest.raises(ValueError, match="read-only"):
        check_lookups([{"id": "bad", "after_lookups": ["search_events", "create_event"]}])


# Outcome correctness (#84): an item's expected end state against the owner's stored rows and
# fake calendar after the full agent loop. Each kind the label lists must match as a list (same
# length, rows paired one to one, by the argument-matching rules); a kind it omits is unchecked.
DEADLINE_ID = "6a1f0c52-7f5e-4f43-9a55-2d1f0b9a7c11"
END_STATE: dict[str, list[dict[str, Any]]] = {
    "courses": [
        {"id": "c-1", "code": "CS 429", "term": "Fall 2026", "purge_after": None},
        {"id": "c-2", "code": "M 408C", "term": "Summer 2026", "purge_after": "2026-11-19"},
    ],
    "grading_components": [
        {"id": "gc-1", "course": "CS 429", "name": "Labs", "weight": 0.4},
        {"id": "gc-2", "course": "CS 429", "name": "Exams", "weight": 0.6},
    ],
    "grading_rules": [
        {"id": "gr-1", "course": "CS 429", "kind": "drop_lowest", "params": {"component": "Labs"}}
    ],
    "grading_scale": [
        {"id": "gs-1", "course": "CS 429", "letter": "A", "min_percent": 90.0},
        {"id": "gs-2", "course": "CS 429", "letter": "A-", "min_percent": 87.0},
    ],
    "deadlines": [
        {
            "id": DEADLINE_ID,
            "course": "CS 429",
            "title": "Lab 3: Cache Simulator",
            "type": "assignment",
            "due_at": "2026-10-23T23:59:00-05:00",
        },
        {
            "id": "d-2",
            "course": "CS 429",
            "title": "HW5",
            "type": "assignment",
            "due_at": "2026-10-24T04:59:00+00:00",
        },
    ],
    "grades": [
        {
            "id": "g-1",
            "course": "CS 429",
            "component": "Labs",
            "label": "Lab 2",
            "score": 9.0,
            "max_score": 10.0,
        },
    ],
    "pending_actions": [
        {
            "id": "p-1",
            "action_type": "add_deadlines_to_calendar",
            "payload": {"deadline_ids": [DEADLINE_ID, "d-2"]},
            "summary": "Add 2 deadlines to your calendar",
            "status": "open",
        }
    ],
    "calendar_events": [
        {"id": "evt-gym", "summary": "Gym", "start": "2026-10-21T07:00:00-05:00"},
        {
            "id": "created_1",
            "summary": "CS 429 Study Session",
            "start": "2026-10-22T19:00:00-05:00",
        },
    ],
}


def test_an_expected_end_state_matches_the_stored_rows_with_references_and_nested_lists() -> None:
    expected = resolve_refs(
        {
            # Rows in any order, only the listed fields, dates naming the same instant.
            "deadlines": [
                {"title": "hw5", "due_at": "2026-10-23T23:59"},
                {"id": "{deadline:Lab 3: Cache Simulator}", "course": "CS 429"},
            ],
            "grades": [{"component": "labs", "label": "lab 2", "score": 9, "max_score": 10}],
            # A nested list of references, paired in any order.
            "pending_actions": [
                {
                    "status": "open",
                    "payload": {"deadline_ids": ["d-2", "{deadline:Lab 3: Cache Simulator}"]},
                }
            ],
            "calendar_events": [
                {"summary": "study", "start": "2026-10-22T19:00"},
                {"summary": "gym"},
            ],
        },
        {"deadline:Lab 3: Cache Simulator": DEADLINE_ID},
    )
    assert state_matches(expected, END_STATE)
    # A kept Course's Purge date, the grading scheme and the Grading Scale (#84 review).
    assert state_matches(
        {
            "courses": [
                {"code": "M 408C", "purge_after": "2026-11-19"},
                {"code": "CS 429", "purge_after": None},
            ],
            "grading_components": [
                {"name": "exams", "weight": 0.6},
                {"name": "labs", "weight": 0.4},
            ],
            "grading_rules": [{"kind": "drop_lowest"}],
            "grading_scale": [
                {"letter": "A-", "min_percent": 87},
                {"letter": "A", "min_percent": 90},
            ],
        },
        END_STATE,
    )
    # A kind the label leaves out is not checked; an empty list says none should be left.
    assert state_matches({}, END_STATE)
    assert state_matches({"grades": []}, {**END_STATE, "grades": []})


@pytest.mark.parametrize(
    "expected",
    [
        # A Deadline left over (the label lists one; two are stored): lists match by length.
        {"deadlines": [{"title": "HW5"}]},
        # The Grade stored with the wrong score.
        {"grades": [{"label": "Lab 2", "score": 10}]},
        # A Pending Action still open that should have executed.
        {"pending_actions": [{"status": "executed"}]},
        # A nested list with a different member.
        {"pending_actions": [{"payload": {"deadline_ids": [DEADLINE_ID, "d-3"]}}]},
        # An event at the wrong time.
        {
            "calendar_events": [
                {"summary": "gym"},
                {"summary": "study", "start": "2026-10-22T20:00"},
            ]
        },
        # Nothing should be left, but a Course is.
        {"courses": []},
        # "keep M 408C" not done: its Purge date is not the kept one.
        {"courses": [{"code": "CS 429"}, {"code": "M 408C", "purge_after": "2026-11-05"}]},
        # The weights not corrected.
        {"grading_components": [{"name": "Labs", "weight": 0.5}, {"name": "Exams", "weight": 0.5}]},
        # A rule left that should have been dropped.
        {"grading_rules": []},
        # "A-" is not "A": the scale must hold the letter as written.
        {"grading_scale": [{"letter": "A", "min_percent": 90}, {"letter": "A", "min_percent": 87}]},
    ],
)
def test_an_end_state_that_differs_does_not_match(expected: dict[str, Any]) -> None:
    assert not state_matches(expected, END_STATE)


def test_outcome_correctness_counts_only_items_with_an_expected_end_state() -> None:
    labels: list[dict[str, Any]] = [
        # Right first call, right outcome.
        {
            "id": "a",
            "source": "owner",
            "tool": "create_event",
            "args": {"title": "gym"},
            "expected_state": {"calendar_events": [{"summary": "gym"}]},
        },
        # Right first call, wrong outcome: the event was created twice.
        {
            "id": "b",
            "source": "owner",
            "tool": "create_event",
            "args": {"title": "gym"},
            "expected_state": {"calendar_events": [{"summary": "gym"}]},
        },
        # No expected end state: not counted.
        {"id": "c", "source": "claude", "tool": None, "args": {}},
        # The run failed: wrong, whatever was stored.
        {"id": "d", "source": "claude", "tool": None, "args": {}, "expected_state": {"grades": []}},
    ]
    gym = {"calendar_events": [{"id": "created_1", "summary": "Gym"}]}
    twice = {
        "calendar_events": [
            {"id": "created_1", "summary": "Gym"},
            {"id": "created_2", "summary": "Gym"},
        ]
    }
    predictions = {
        "a": _prediction(("create_event", {"title": "Gym"})),
        "b": _prediction(("create_event", {"title": "Gym"})),
        "c": _prediction(),
    }
    result = score(
        labels,
        predictions,
        end_states={"a": gym, "b": twice, "c": gym, "d": {"grades": []}},
        state_changing=WRITES,
    )

    assert [i.outcome for i in result.per_item] == [True, False, None, False]
    assert (result.outcome_items, result.outcome) == (3, 1)
    assert result.outcome_rate == pytest.approx(1 / 3)
    assert result.per_item[1].correct_args  # the first call was right; the outcome was not

    repeated = RepeatedScore([result, result])
    outcome = repeated.estimate("outcome")
    assert (outcome.items, outcome.successes, outcome.rate, outcome.pass_k) == (3, 2, 1 / 3, 1 / 3)
    assert repeated.per_item["a"]["outcome"] == [True, True]
    assert "outcome" not in repeated.per_item["c"]
    assert repeated.by_source["owner"]["outcome"].rate == 0.5
    assert repeated.by_source["claude"]["outcome"].items == 1
    assert repeated.by_tool["create_event"]["outcome"].items == 2


def test_a_missing_end_state_is_a_wrong_outcome() -> None:
    labels: list[dict[str, Any]] = [
        {"id": "a", "tool": None, "args": {}, "expected_state": {"grades": []}}
    ]
    result = score(labels, {"a": _prediction()}, state_changing=WRITES)
    assert result.per_item[0].outcome is False


@pytest.mark.parametrize(
    ("calls", "category"),
    [
        ([], "ask-vs-act"),
        ([ToolCall("search_events", {})], "wrong-tool"),
        ([ToolCall("create_event", {"title": "gym"})] * 2, "harmful-extra-call"),
        ([ToolCall("search_events", {}), ToolCall("create_event", {})], "entity-resolution"),
    ],
)
def test_one_primary_failure_for_an_expected_write(calls: list[ToolCall], category: str) -> None:
    label = {"id": "gym", "tool": "create_event", "args": {"title": "gym"}}
    prediction = Prediction(calls)
    (item,) = score([label], {"gym": prediction}).per_item
    assert failure_category(item, prediction, label) == category
