"""The tools the agent is given."""

from app.agent import availability_tools, calendar_tools, create_tools, preference_tools
from app.agent.tools import ToolRegistry


def default_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            calendar_tools.LIST_EVENTS,
            calendar_tools.SEARCH_EVENTS,
            availability_tools.FIND_FREE_TIME,
            create_tools.CREATE_EVENT,
            preference_tools.UPDATE_PREFERENCES,
        ]
    )
