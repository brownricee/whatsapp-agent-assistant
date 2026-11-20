"""The tools the agent is given."""

from app.agent import calendar_tools, preference_tools
from app.agent.tools import ToolRegistry


def default_registry() -> ToolRegistry:
    return ToolRegistry([calendar_tools.LIST_EVENTS, preference_tools.UPDATE_PREFERENCES])
