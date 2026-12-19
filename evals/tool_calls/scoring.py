"""The tool-call scorer: labels and predictions in, metrics out. Pure: no database, no API.

A label is a dataset item's ``id``, expected ``tool`` (None: the model should answer without a
tool, e.g. to ask a question) and expected key ``args``. A prediction is the tool calls of the
model's first response for that item. The item has the correct tool when any of those calls has
the expected name, and correct arguments when such a call's arguments also match.

Argument matching, per argument the label lists (the others are ignored):
- an ISO datetime ("2026-10-22T19:00", offset optional; none means the eval timezone) matches a
  value naming the same instant. The value may be ISO with or without an offset, or the user's
  own words ("Thursday 7pm"), which are resolved as the tools resolve them, at the frozen clock;
- an ISO date ("2026-10-23") matches a value resolving to that day;
- any other string matches a string containing it, ignoring case;
- None matches a missing or null argument;
- an object matches an object whose keys match every key the label lists, by these same rules
  (the others are ignored);
- a list matches a list of the same length whose items pair up one to one, in any order, by
  these same rules (grading components, letters, what-ifs, Deadline ids);
- anything else must be equal (a bool only to a bool).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from app.core.dates import DateResolutionError, localize, resolve_moment
from evals.clock import EVAL_TZ, FROZEN_NOW


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class Prediction:
    """The tool calls of the model's first response, in order; empty when it called none."""

    calls: list[ToolCall] = field(default_factory=list)


@dataclass(frozen=True)
class ItemScore:
    id: str
    correct_tool: bool
    correct_args: bool
    expected_tool: str | None  # None: no tool call expected


@dataclass(frozen=True)
class ToolTally:
    """The counts for the items expecting one tool."""

    items: int
    correct_tool: int
    correct_args: int


@dataclass(frozen=True)
class ToolCallScore:
    items: int
    correct_tool: int
    correct_args: int
    per_item: list[ItemScore]

    @property
    def tool_accuracy(self) -> float:
        return self.correct_tool / self.items if self.items else 0.0

    @property
    def args_accuracy(self) -> float:
        return self.correct_args / self.items if self.items else 0.0

    @property
    def by_tool(self) -> dict[str | None, ToolTally]:
        """The counts per expected tool (None: no tool expected), in first-seen order."""
        groups: dict[str | None, list[ItemScore]] = {}
        for item in self.per_item:
            groups.setdefault(item.expected_tool, []).append(item)
        return {
            tool: ToolTally(
                items=len(group),
                correct_tool=sum(i.correct_tool for i in group),
                correct_args=sum(i.correct_args for i in group),
            )
            for tool, group in groups.items()
        }


def _expected_moment(value: str) -> datetime | date | None:
    """The datetime or date an expected string names, or None when it is plain text."""
    try:
        return date.fromisoformat(value)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _predicted_moment(value: Any, *, now: datetime, tz: ZoneInfo) -> datetime | None:
    """A predicted value as an aware datetime, or None when it names no time."""
    if not isinstance(value, str):
        return None
    try:
        iso = datetime.fromisoformat(value.strip())
    except ValueError:
        pass
    else:
        if iso.tzinfo is not None:  # the tools refuse offsets, but the instant is still clear
            return iso
    try:
        return resolve_moment(value, now=now, tz=tz).at
    except DateResolutionError:
        return None


def _lists_match(
    expected: Sequence[Any], predicted: Sequence[Any], *, now: datetime, tz: ZoneInfo
) -> bool:
    """Same length, and every expected item paired with its own matching predicted item."""
    if len(expected) != len(predicted):
        return False
    paired: dict[int, int] = {}  # predicted index -> expected index

    def place(e: int, tried: set[int]) -> bool:  # augmenting path (Kuhn's algorithm)
        for p, value in enumerate(predicted):
            if p in tried or not _value_matches(expected[e], value, now=now, tz=tz):
                continue
            tried.add(p)
            if p not in paired or place(paired[p], tried):
                paired[p] = e
                return True
        return False

    return all(place(e, set()) for e in range(len(expected)))


def _value_matches(expected: Any, predicted: Any, *, now: datetime, tz: ZoneInfo) -> bool:
    if expected is None:
        return predicted is None
    if isinstance(expected, Mapping):
        return isinstance(predicted, Mapping) and args_match(expected, predicted, now=now, tz=tz)
    if isinstance(expected, list):
        return isinstance(predicted, list) and _lists_match(expected, predicted, now=now, tz=tz)
    if isinstance(expected, str):
        if not isinstance(predicted, str):
            return False
        moment = _expected_moment(expected)
        if moment is None:
            return expected.casefold() in predicted.casefold()
        got = _predicted_moment(predicted, now=now, tz=tz)
        if got is None:
            return False
        if isinstance(moment, datetime):
            want = moment if moment.tzinfo is not None else localize(moment, tz)
            return got.astimezone(UTC) == want.astimezone(UTC)
        return got.astimezone(tz).date() == moment
    if isinstance(expected, bool) or isinstance(predicted, bool):
        return isinstance(expected, bool) and isinstance(predicted, bool) and expected == predicted
    return bool(expected == predicted)


def args_match(
    expected: Mapping[str, Any],
    predicted: Mapping[str, Any],
    *,
    now: datetime = FROZEN_NOW,
    tz: ZoneInfo = EVAL_TZ,
) -> bool:
    """Whether ``predicted`` has every argument ``expected`` lists, each matching."""
    return all(
        _value_matches(value, predicted.get(name), now=now, tz=tz)
        for name, value in expected.items()
    )


def _score_item(label: Mapping[str, Any], prediction: Prediction | None) -> ItemScore:
    item_id = str(label["id"])
    tool = label.get("tool")
    if prediction is None:
        return ItemScore(item_id, correct_tool=False, correct_args=False, expected_tool=tool)
    if tool is None:
        right = not prediction.calls
        return ItemScore(item_id, correct_tool=right, correct_args=right, expected_tool=None)
    named = [call for call in prediction.calls if call.name == tool]
    expected_args = label.get("args") or {}
    return ItemScore(
        item_id,
        correct_tool=bool(named),
        correct_args=any(args_match(expected_args, call.args) for call in named),
        expected_tool=tool,
    )


def score(
    labels: Sequence[Mapping[str, Any]], predictions: Mapping[str, Prediction]
) -> ToolCallScore:
    """Score every labelled item; one with no prediction (its run failed) counts as wrong."""
    per_item = [_score_item(label, predictions.get(str(label["id"]))) for label in labels]
    return ToolCallScore(
        items=len(per_item),
        correct_tool=sum(i.correct_tool for i in per_item),
        correct_args=sum(i.correct_args for i in per_item),
        per_item=per_item,
    )
