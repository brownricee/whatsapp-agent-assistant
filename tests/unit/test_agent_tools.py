"""Every registered tool is a valid Anthropic tool definition, requests a tool cannot act on are
refused before Calendar is asked, a truncated calendar read is never mistaken for a complete one,
a user-owned event is never changed directly, and the worker needs its API key."""

import json
import re
import uuid
from datetime import datetime
from typing import Any, cast
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.registry import default_registry
from app.agent.tools import ToolContext
from app.user_calendar import Event, Events, FreeTime, UserCalendar
from app.worker import startup

CHICAGO = ZoneInfo("America/Chicago")
NOW = datetime(2026, 11, 19, 10, 0, tzinfo=CHICAGO)


class StubCalendar:
    """Stands in for UserCalendar at the tools' seam: every read finds nothing (but the ``events``
    given by id), with Google's page cut short when ``truncated``; reads are counted and any
    write fails the tool."""

    def __init__(self, *, truncated: bool = False, events: list[Event] | None = None) -> None:
        self.tz = CHICAGO
        self.truncated = truncated
        self.reads = 0
        self._by_id = {e.id: e for e in events or []}

    async def event(self, event_id: str) -> Event | None:
        return self._by_id.get(event_id)

    async def conflicts(self, span: Any, *, ignoring: str | None = None) -> Events:
        self.reads += 1
        return Events([], self.truncated)

    async def free_time(self, span: Any, **hours: Any) -> FreeTime:
        self.reads += 1
        return FreeTime([], [], self.truncated)

    async def insert(self, **fields: Any) -> Any:
        raise AssertionError("nothing should be booked")

    async def patch(self, event_id: str, **fields: Any) -> Any:
        raise AssertionError("nothing should be changed")


def _ctx(calendar: Any) -> ToolContext:
    return ToolContext(
        user_id=uuid.uuid4(),
        session=cast(AsyncSession, None),
        calendar=cast(UserCalendar, calendar),
        now=NOW,
        inbound_message_id=uuid.uuid4(),
    )


def test_every_registered_tool_produces_a_valid_tool_schema() -> None:
    tools = default_registry().tools
    assert tools, "no tools registered"
    names = [t.name for t in tools]
    assert len(set(names)) == len(names)
    for tool in tools:
        schema = tool.schema()
        assert set(schema) == {"name", "description", "input_schema"}
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", schema["name"])
        assert schema["description"].strip()
        input_schema = schema["input_schema"]
        assert input_schema["type"] == "object"
        assert input_schema["properties"], f"{tool.name} takes no described input"
        assert set(input_schema.get("required", [])) <= set(input_schema["properties"])
        for name, prop in input_schema["properties"].items():
            assert prop.get("description"), f"{tool.name}.{name} has no description"
        json.dumps(schema)  # serializable as sent to the API


# What a schema tells the model about its input: every keyword but ``title``, ``discriminator``,
# an optional field's null branch and its ``default: null``, which the trimming drops. Keywords
# holding subschemas are walked rather than compared whole.
_DROPPED = ("title", "discriminator")
_WALKED = ("properties", "$defs", "items", "additionalProperties", "anyOf", "oneOf", "allOf")


def _facts(schema: Any, path: tuple[str, ...] = ()) -> set[tuple[Any, ...]]:
    facts: set[tuple[Any, ...]] = set()
    if not isinstance(schema, dict):
        facts.add((path, "schema", schema))  # e.g. additionalProperties: true
        return facts
    for key, value in schema.items():
        if key in _DROPPED or key in _WALKED or (key == "default" and value is None):
            continue
        if key == "required":
            value = sorted(value)
        facts.add((path, key, json.dumps(value, sort_keys=True)))
    for key in ("properties", "$defs"):
        for name, sub in schema.get(key, {}).items():
            facts.add((path, key, name))
            facts |= _facts(sub, (*path, key, name))
    for key in ("items", "additionalProperties"):
        if key in schema:
            facts |= _facts(schema[key], (*path, key))
    for key in ("anyOf", "oneOf", "allOf"):
        branches = [b for b in schema.get(key, []) if b != {"type": "null"}]
        if key == "anyOf" and len(branches) == 1:
            facts |= _facts(branches[0], path)  # an optional field: the branch is the field
            continue
        for n, sub in enumerate(branches):
            facts |= _facts(sub, (*path, key, str(n)))
    return facts


def test_trimmed_schemas_keep_everything_the_model_is_told_about_each_input() -> None:
    for tool in default_registry().tools:
        full = tool.input_model.model_json_schema()
        lean = tool.schema()["input_schema"]
        assert _facts(lean) == _facts(full), tool.name
        assert len(json.dumps(lean)) < len(json.dumps(full)), tool.name
        assert not _has_title(lean), tool.name


def _has_title(schema: Any) -> bool:
    """Whether a ``title`` keyword is left anywhere (a property named title is not one)."""
    if not isinstance(schema, dict):
        return False
    if isinstance(schema.get("title"), str):
        return True
    subs = [*schema.get("properties", {}).values(), *schema.get("$defs", {}).values()]
    subs += [schema.get(k) for k in ("items", "additionalProperties")]
    subs += [b for k in ("anyOf", "oneOf", "allOf") for b in schema.get(k, [])]
    return any(_has_title(s) for s in subs)


@pytest.mark.parametrize(
    ("tool", "args", "says"),
    [
        ("create_event", {"title": "A", "start": "Friday 3pm", "end": "Friday 2pm"}, "ends before"),
        ("create_event", {"title": "A", "start": "not a time"}, "Ask the user when"),
        ("create_event", {"title": "   ", "start": "Friday 3pm"}, "no title"),
        ("create_event", {"title": "A", "start": ["Friday 1pm", "Friday 3pm"]}, "one event per"),
        ("create_event", {"title": ["A", "B"], "start": ["Fri 1pm", "Fri 3pm"]}, "one event per"),
        (
            "find_free_time",
            {"when": "friday", "earliest_hour": 20, "latest_hour": 9},
            "latest_hour",
        ),
        ("find_free_time", {"when": "yesterday"}, "already over"),
        ("search_events", {"query": "  "}, "query is empty"),
        ("list_events", {"when": "not a date at all"}, "which dates"),
    ],
)
async def test_requests_a_tool_cannot_act_on_are_refused_without_asking_calendar(
    tool: str, args: dict[str, Any], says: str
) -> None:
    calendar = StubCalendar()

    result = await default_registry().run(tool, args, _ctx(calendar))

    assert result.is_error
    assert says in json.loads(result.content)["error"]
    assert calendar.reads == 0


async def test_find_free_time_says_its_answer_may_be_incomplete_when_truncated() -> None:
    result = await default_registry().run(
        "find_free_time", {"when": "friday"}, _ctx(StubCalendar(truncated=True))
    )

    found = json.loads(result.content)
    assert not result.is_error
    assert found["truncated"] is True
    assert "may be incomplete" in found["note"]


async def test_create_event_books_nothing_when_a_truncated_check_found_no_conflicts() -> None:
    calendar = StubCalendar(truncated=True)

    result = await default_registry().run(
        "create_event", {"title": "Study", "start": "Friday 3pm"}, _ctx(calendar)
    )

    found = json.loads(result.content)
    assert not result.is_error
    assert (found["created"], found["truncated"], found["conflicts"]) == (False, True, [])
    assert "could not be checked for conflicts" in found["note"]


def _gym(*, bot_created: bool, all_day: bool = False) -> Event:
    start = datetime(2026, 11, 19, 7, 0, tzinfo=CHICAGO)
    end = datetime(2026, 11, 19, 8, 0, tzinfo=CHICAGO)
    return Event("gym", "Gym", start, end, all_day, False, None, bot_created)


@pytest.mark.parametrize(
    ("args", "says"),
    [
        ({"event_id": "nope", "title": "Lift"}, "no event with that id"),
        ({"event_id": "gym"}, "Nothing to change"),
        ({"event_id": "gym", "title": "  "}, "empty title"),
        ({"event_id": "gym", "start": "not a time"}, "Ask the user when"),
        ({"event_id": "gym", "start": "Friday 9am", "end": "Friday 8am"}, "ends before"),
    ],
)
async def test_update_requests_it_cannot_act_on_change_nothing(
    args: dict[str, Any], says: str
) -> None:
    calendar = StubCalendar(events=[_gym(bot_created=True)])

    result = await default_registry().run("update_event", args, _ctx(calendar))

    assert result.is_error
    assert says in json.loads(result.content)["error"]
    assert calendar.reads == 0


async def test_update_event_on_a_user_owned_event_is_refused_with_use_propose_action() -> None:
    calendar = StubCalendar(events=[_gym(bot_created=False)])

    result = await default_registry().run(
        "update_event", {"event_id": "gym", "start": "Friday 7am"}, _ctx(calendar)
    )

    assert result.is_error
    assert "propose_action" in json.loads(result.content)["error"]
    assert calendar.reads == 0


async def test_the_worker_refuses_to_start_without_an_anthropic_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import get_settings

    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    get_settings.cache_clear()

    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        await startup({})


def test_deleting_is_only_offered_through_a_pending_action_never_as_a_direct_tool() -> None:
    names = {t.name for t in default_registry().tools}
    assert {"propose_action", "confirm_action", "cancel_action"} <= names
    assert not any("delete" in name for name in names)


STUDY = {"title": "Study session", "start": "2026-11-24T19:00"}


@pytest.mark.parametrize(
    ("payload_for", "says"),
    [
        ({"update_event": {"start": "Friday 7am"}}, "event_id"),
        ({"update_event": {"event_id": "gym"}}, "Nothing to change"),
        ({"update_event": {"event_id": "gym", "when": "Friday"}}, "when"),
        ({"bulk_create_events": {"events": []}}, "events"),
        ({"bulk_create_events": {"events": [STUDY]}}, "2 to 50 events"),
        (
            {"bulk_create_events": {"events": [{**STUDY, "repeat_weekly": 27}]}},
            "repeat_weekly",
        ),
        ({"bulk_create_events": {"events": "every Tuesday"}}, "events"),
        ({"bulk_create_events": {"events": [STUDY, {"start": "Friday 3pm"}]}}, "events.1.title"),
        ({"bulk_create_events": {"events": [STUDY, {**STUDY, "end": "x", "y": 1}]}}, "events.1.y"),
        ({"bulk_create_events": {"events": [STUDY, {**STUDY, "start": "not a time"}]}}, "Event 2"),
        (
            {"bulk_create_events": {"events": [STUDY, {**STUDY, "end": "2026-11-24T18:00"}]}},
            "ends before",
        ),
        ({"bulk_create_events": {"events": [STUDY, {**STUDY, "title": "  "}]}}, "no title"),
    ],
)
async def test_a_malformed_proposal_is_refused_with_an_error_and_nothing_is_read_or_stored(
    payload_for: dict[str, Any], says: str
) -> None:
    [(action_type, payload)] = payload_for.items()
    calendar = StubCalendar()

    result = await default_registry().run(
        "propose_action", {"action_type": action_type, "payload": payload}, _ctx(calendar)
    )

    assert result.is_error
    assert says in json.loads(result.content)["error"]
    assert calendar.reads == 0  # and the session, None here, was never touched


def test_the_registry_splits_read_only_tools_from_state_changing_ones() -> None:
    """Harmful Action (eval) counts state-changing calls; a new tool must pick a side."""
    registry = default_registry()
    assert registry.state_changing == {t.name for t in registry.tools} - {
        "list_events",
        "search_events",
        "find_free_time",
        "get_deadlines",
        "search_syllabus",
        "get_grading_scheme",
        "calculate_needed_score",
    }
