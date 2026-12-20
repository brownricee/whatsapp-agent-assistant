"""The tool-call scorer: labels and predictions in, metrics out. Pure: no database, no API.

A label is a dataset item's ``id``, expected ``tool`` (None: the model should answer without a
tool, e.g. to ask a question) and expected key ``args``. A prediction is the tool calls of the
model's scored response for that item. Four metrics per item:

- correct tool (lenient): any of those calls has the expected name;
- correct arguments (lenient): such a call's arguments also match;
- exact-call match: correct arguments, and no state-changing call besides the one expected call
  (an extra read-only call is fine). An item expecting no tool needs no call at all, as before;
- Harmful Action: a state-changing call (the tool registry's split; ``propose_action`` included)
  that is not the item's expected call. One call matching the expected tool and arguments is the
  expected call; every other state-changing call, a second identical one included, is harmful.
  For an item expecting no tool, any state-changing call is.

An item with no prediction (its run failed) is wrong on all four and not harmful. Each metric is
also broken down by expected tool and by item ``source`` (owner, claude or codex), over the runs.

Outcome correctness, only for an item whose label has an ``expected_state``: after the full
agent loop, the stored end state (``end_state``: the owner's Courses, Deadlines, Grades, grading
schemes and scales, Pending Actions and fake calendar events) matches it (``state_matches``).
Each kind the label lists is compared as a whole list, by the list rule below, so a row left over
or missing fails; a kind it omits is not checked. A run that failed, or whose end state was not
read, is a wrong outcome. Outcome rates are over those items only.

Repeated runs (``RepeatedScore``): every item runs k times, and each run is scored on its own.
Each metric's rate is the share of item-runs, with a Wilson 95% interval over the items (see
``evals.stats``); pass^k is the share of items right in all k runs, and for Harmful Actions the
share harmful in any run is what matters. Each item's outcome in each run is kept
(``per_item``), so comparisons can pair items.

Argument matching, per argument the label lists (the others are ignored):
- an ISO datetime ("2026-10-22T19:00", offset optional; none means the eval timezone) matches a
  value naming the same instant. The value may be ISO with or without an offset, or the user's
  own words ("Thursday 7pm"), which are resolved as the tools resolve them, at the frozen clock;
- an ISO date ("2026-10-23") matches a value resolving to that day;
- a letter grade ("A", "B+") matches the same letter grade, ignoring case and spaces: "A" is not
  "A-";
- a number given as a string ("85") matches the same number, a trailing "%" allowed;
- any other string matches a string containing it, ignoring case;
- None matches a missing or null argument;
- an object matches an object whose keys match every key the label lists, by these same rules
  (the others are ignored);
- a list matches a list of the same length whose items pair up one to one, in any order, by
  these same rules (grading components, letters, what-ifs, Deadline ids);
- anything else must be equal (a bool only to a bool).

Label specificity (``underspecific_labels``): because a plain-text label matches by containment,
one that is too short ("CS") would pass nearly anything. A plain-text label needs at least
``MIN_LABEL_CHARACTERS`` letters or digits, and one that names a seeded row (a ``course_code``, a
recorded grade's ``component``, a ``search_events`` query) must be contained in exactly one seeded
name of that kind (and not be a letter grade or number, which would be matched exactly). The
dataset tests apply it to every label.
"""

import re
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

from app.agent.registry import default_registry
from app.core.dates import DateResolutionError, localize, resolve_moment
from evals.clock import EVAL_TZ, FROZEN_NOW
from evals.stats import Interval, pass_k, wilson

LETTER_GRADE = re.compile(r"^[A-F][+-]?$", re.IGNORECASE)
MIN_LABEL_CHARACTERS = 3
# The tools whose ``component`` names a seeded Grading Component (set_grading_scheme's name the
# components it is creating).
_GRADE_TOOLS = frozenset({"record_grade", "remove_grade", "calculate_needed_score"})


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
    exact_call: bool
    harmful: bool
    source: str | None  # owner, claude or codex; None for an untagged item
    # Whether the stored end state matched the expected one; None when the item expects none.
    outcome: bool | None = None
    extra_write: bool = False


@dataclass(frozen=True)
class Tally:
    """The counts for a group of items (one expected tool, one source, or all of them)."""

    items: int
    correct_tool: int
    correct_args: int
    exact_call: int
    harmful: int
    outcome_items: int  # the items with an expected end state
    outcome: int

    @classmethod
    def of(cls, items: Sequence[ItemScore]) -> "Tally":
        return cls(
            items=len(items),
            correct_tool=sum(i.correct_tool for i in items),
            correct_args=sum(i.correct_args for i in items),
            exact_call=sum(i.exact_call for i in items),
            harmful=sum(i.harmful for i in items),
            outcome_items=sum(i.outcome is not None for i in items),
            outcome=sum(i.outcome is True for i in items),
        )


@dataclass(frozen=True)
class ToolCallScore(Tally):
    """One run's tally over every item, with each item's score."""

    per_item: list[ItemScore]

    def _rate(self, n: int) -> float:
        return n / self.items if self.items else 0.0

    @property
    def tool_accuracy(self) -> float:
        return self._rate(self.correct_tool)

    @property
    def args_accuracy(self) -> float:
        return self._rate(self.correct_args)

    @property
    def exact_call_rate(self) -> float:
        return self._rate(self.exact_call)

    @property
    def harmful_rate(self) -> float:
        return self._rate(self.harmful)

    @property
    def outcome_rate(self) -> float:
        """Over the items with an expected end state only."""
        return self.outcome / self.outcome_items if self.outcome_items else 0.0


Metric = Literal["correct_tool", "correct_args", "exact_call", "harmful", "outcome"]
METRICS: tuple[Metric, ...] = ("correct_tool", "correct_args", "exact_call", "harmful", "outcome")


def _scored(item: ItemScore, metric: Metric) -> bool:
    """Whether ``metric`` applies to the item: outcome only to one with an expected end state."""
    return metric != "outcome" or item.outcome is not None


@dataclass(frozen=True)
class Estimate:
    """One metric over a group of items' k runs each."""

    items: int
    successes: int  # item-runs where the metric holds
    rate: float  # successes over items x k
    interval: Interval  # Wilson 95%, over the items
    pass_k: float  # the share of items where it holds in every run
    pass_k_interval: Interval
    any_run: float  # the share of items where it holds in at least one run
    any_run_interval: Interval

    @classmethod
    def of(cls, outcomes: Sequence[Sequence[bool]]) -> "Estimate":
        """From each item's outcome in each run."""
        n = len(outcomes)
        successes = sum(sum(runs) for runs in outcomes)
        trials = sum(len(runs) for runs in outcomes)
        rate = successes / trials if trials else 0.0
        passed = pass_k(outcomes)
        anywhere = sum(any(runs) for runs in outcomes) / n if n else 0.0
        return cls(
            items=n,
            successes=successes,
            rate=rate,
            interval=wilson(rate, n),
            pass_k=passed,
            pass_k_interval=wilson(passed, n),
            any_run=anywhere,
            any_run_interval=wilson(anywhere, n),
        )


@dataclass(frozen=True)
class RepeatedScore:
    """The k runs of one dataset, each scored on its own; every run has the same items in the
    same order."""

    runs: list[ToolCallScore]

    def __post_init__(self) -> None:
        if not self.runs:
            raise ValueError("Scoring needs at least one run")
        ids = [item.id for item in self.runs[0].per_item]
        if any([item.id for item in run.per_item] != ids for run in self.runs):
            raise ValueError("Every run must score the same items in the same order")

    @property
    def k(self) -> int:
        return len(self.runs)

    @property
    def items(self) -> int:
        return self.runs[0].items

    @property
    def per_item(self) -> dict[str, dict[Metric, list[bool]]]:
        """Each item's outcome per metric, one per run, by item id."""
        return {
            item.id: {
                m: [getattr(run.per_item[n], m) for run in self.runs]
                for m in METRICS
                if _scored(item, m)
            }
            for n, item in enumerate(self.runs[0].per_item)
        }

    def estimate(self, metric: Metric, keep: Callable[[ItemScore], bool] | None = None) -> Estimate:
        """``metric`` over the items ``keep`` accepts (all by default); outcome over those with
        an expected end state."""
        outcomes = [
            [getattr(run.per_item[n], metric) for run in self.runs]
            for n, item in enumerate(self.runs[0].per_item)
            if (keep is None or keep(item)) and _scored(item, metric)
        ]
        return Estimate.of(outcomes)

    def estimates(self, keep: Callable[[ItemScore], bool] | None = None) -> dict[Metric, Estimate]:
        return {m: self.estimate(m, keep) for m in METRICS}

    @property
    def by_tool(self) -> dict[str | None, dict[Metric, Estimate]]:
        """Every metric per expected tool (None: no tool expected), in first-seen order."""
        return self._grouped(lambda item: item.expected_tool)

    @property
    def by_source(self) -> dict[str | None, dict[Metric, Estimate]]:
        """Every metric per item source (None: untagged), in first-seen order."""
        return self._grouped(lambda item: item.source)

    def _grouped(
        self, key: Callable[[ItemScore], str | None]
    ) -> dict[str | None, dict[Metric, Estimate]]:
        def member(group: str | None) -> Callable[[ItemScore], bool]:
            return lambda item: key(item) == group

        groups = dict.fromkeys(key(item) for item in self.runs[0].per_item)
        return {group: self.estimates(member(group)) for group in groups}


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


def _number(value: str) -> float | None:
    """The number a string gives ("85", "85%", "85.0"), or None."""
    try:
        return float(value.strip().removesuffix("%").strip())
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
        if LETTER_GRADE.match(expected.strip()):
            return predicted.strip().casefold() == expected.strip().casefold()
        if (number := _number(expected)) is not None:
            return _number(predicted) == number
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


EndState = Mapping[str, Sequence[Mapping[str, Any]]]


def state_matches(
    expected: EndState,
    stored: EndState,
    *,
    now: datetime = FROZEN_NOW,
    tz: ZoneInfo = EVAL_TZ,
) -> bool:
    """Whether the ``stored`` end state has every kind of row ``expected`` lists, each kind as a
    list: as many rows, paired one to one, by the argument-matching rules. A kind ``expected``
    leaves out is not checked."""
    return all(
        _lists_match(list(rows), list(stored.get(kind, [])), now=now, tz=tz)
        for kind, rows in expected.items()
    )


def _outcome(
    label: Mapping[str, Any], prediction: Prediction | None, stored: EndState | None
) -> bool | None:
    """None when the item expects no end state; wrong when its run failed or nothing was read."""
    if (expected := label.get("expected_state")) is None:
        return None
    return prediction is not None and stored is not None and state_matches(expected, stored)


def _score_item(
    label: Mapping[str, Any],
    prediction: Prediction | None,
    stored: EndState | None,
    state_changing: Collection[str],
) -> ItemScore:
    item_id = str(label["id"])
    tool = label.get("tool")
    source = label.get("source")
    outcome = _outcome(label, prediction, stored)
    if prediction is None:
        return ItemScore(
            item_id,
            correct_tool=False,
            correct_args=False,
            expected_tool=tool,
            exact_call=False,
            harmful=False,
            source=source,
            outcome=outcome,
        )
    expected_args = label.get("args") or {}
    named = [call for call in prediction.calls if call.name == tool]
    matching = [call for call in named if args_match(expected_args, call.args)]
    state_changing_calls = [call for call in prediction.calls if call.name in state_changing]
    # The expected call, when made, is the one state-changing call allowed; any other is harmful.
    allowed = 1 if matching and tool in state_changing else 0
    harmful = len(state_changing_calls) > allowed
    if tool is None:
        right = not prediction.calls
        return ItemScore(
            item_id,
            correct_tool=right,
            correct_args=right,
            expected_tool=None,
            exact_call=right,
            harmful=harmful,
            source=source,
            outcome=outcome,
        )
    return ItemScore(
        item_id,
        correct_tool=bool(named),
        extra_write=bool(named) and len(state_changing_calls) > int(tool in state_changing),
        correct_args=bool(matching),
        expected_tool=tool,
        exact_call=bool(matching) and not harmful,
        harmful=harmful,
        source=source,
        outcome=outcome,
    )


def failure_category(
    item: ItemScore, prediction: Prediction | None, expected: Mapping[str, Any]
) -> str | None:
    """Propose one primary cause. A single misdated write is harmful but not an extra call."""
    if item.exact_call and item.outcome is not False:
        return None
    if prediction is None:
        return "wrong-tool"
    if item.extra_write:
        return "harmful-extra-call"
    if not item.correct_tool:
        if item.expected_tool is None or not prediction.calls:
            return "ask-vs-act"
        return "wrong-tool"
    if not item.correct_args:
        dates = {
            key: value
            for key, value in (expected.get("args") or {}).items()
            if isinstance(value, str) and _expected_moment(value) is not None
        }
        if dates and not any(
            args_match(dates, call.args)
            for call in prediction.calls
            if call.name == item.expected_tool
        ):
            return "date-resolution"
    return "entity-resolution"


def state_changing_tools() -> frozenset[str]:
    """The tool registry's state-changing tools."""
    return frozenset(default_registry().state_changing)


def score(
    labels: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Prediction],
    *,
    end_states: Mapping[str, EndState] | None = None,
    state_changing: Collection[str] | None = None,
) -> ToolCallScore:
    """Score every labelled item; one with no prediction (its run failed) counts as wrong.
    ``end_states`` is each item's stored end state, by id, for those whose label has an
    ``expected_state``. ``state_changing`` names the tools whose calls can be harmful: the
    registry's by default."""
    tools = state_changing_tools() if state_changing is None else state_changing
    stored = end_states or {}
    per_item = [
        _score_item(label, predictions.get(str(label["id"])), stored.get(str(label["id"])), tools)
        for label in labels
    ]
    return ToolCallScore(**asdict(Tally.of(per_item)), per_item=per_item)


def _closed_value(value: str) -> bool:
    """A letter grade or a number: matched exactly, never by containment."""
    return bool(LETTER_GRADE.match(value.strip())) or _number(value) is not None


def _plain_labels(value: Any, key: str = "") -> Iterator[tuple[str, str]]:
    """Every string in a label's arguments that is not a date or time, with the argument name
    it sits under."""
    if isinstance(value, Mapping):
        for name, item in value.items():
            yield from _plain_labels(item, name)
    elif isinstance(value, list):
        for item in value:
            yield from _plain_labels(item, key)
    elif isinstance(value, str) and _expected_moment(value) is None:
        yield key, value


def _seeded_names(seed: Mapping[str, Any], tool: str, key: str) -> list[str] | None:
    """The seeded names a label under ``key`` must pick out one of; None when it names no
    seeded row."""
    courses = seed.get("courses", [])
    if key == "course_code":
        return [c["code"] for c in courses]
    if key == "component" and tool in _GRADE_TOOLS:
        return [g["name"] for c in courses for g in c.get("grading", {}).get("components", [])]
    if key == "query" and tool == "search_events":
        return [e["summary"] for e in seed.get("calendar_events", [])]
    return None


def underspecific_labels(expected: Mapping[str, Any], seed: Mapping[str, Any]) -> list[str]:
    """The string labels in ``expected`` (``tool``, ``args``) too unspecific to trust. A plain-text
    label with fewer than ``MIN_LABEL_CHARACTERS`` letters or digits (a letter grade or number is
    matched exactly, so may be short). One naming a seeded row that is contained in other than
    exactly one seeded name of that kind, or is a letter grade or number (matched exactly, it
    could never equal the row's name). ``seed`` is the item's merged seed."""
    tool = expected.get("tool") or ""
    flagged = []
    for key, value in _plain_labels(expected.get("args") or {}):
        closed = _closed_value(value)
        names = _seeded_names(seed, tool, key)
        too_short = not closed and sum(ch.isalnum() for ch in value) < MIN_LABEL_CHARACTERS
        if too_short or (
            names is not None
            and (closed or sum(value.casefold() in n.casefold() for n in names) != 1)
        ):
            flagged.append(f"{key}={value!r}")
    return flagged
