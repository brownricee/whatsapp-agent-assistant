"""Every registered tool is a valid Anthropic tool definition, requests a tool cannot act on are
refused before Calendar is asked, and the worker needs its API key."""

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
from app.user_calendar import UserCalendar
from app.worker import startup

CHICAGO = ZoneInfo("America/Chicago")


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
    ctx = ToolContext(
        user_id=uuid.uuid4(),
        session=cast(AsyncSession, None),
        calendar=cast(UserCalendar, None),  # any Calendar call would fail the tool unexpectedly
        now=datetime(2026, 11, 19, 10, 0, tzinfo=CHICAGO),
        tz=CHICAGO,
        inbound_message_id=uuid.uuid4(),
    )

    result = await default_registry().run(tool, args, ctx)

    assert result.is_error
    assert says in json.loads(result.content)["error"]


async def test_the_worker_refuses_to_start_without_an_anthropic_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import get_settings

    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    get_settings.cache_clear()

    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        await startup({})
