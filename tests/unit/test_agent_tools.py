"""Every registered tool is a valid Anthropic tool definition, and the worker needs its API key."""

import json
import re

import pytest

from app.agent.calendar_tools import default_registry
from app.worker import startup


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


async def test_the_worker_refuses_to_start_without_an_anthropic_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import get_settings

    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    get_settings.cache_clear()

    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        await startup({})
