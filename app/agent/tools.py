"""Tool registry: each tool is a typed function with a Pydantic input model.

The registry turns the models into Anthropic tool schemas and runs a call safely: bad input, an
unreachable Google Calendar or a tool that raises becomes an error result for the model, never a
crash of the run.
"""

import json
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.ingestion.forced_call import IngestionLLM
from app.integrations.google_calendar import CalendarError, GoogleAccessLost
from app.integrations.voyage import VoyageClient
from app.user_calendar import UserCalendar

logger = logging.getLogger(__name__)


class ToolError(Exception):
    """A failure the model can act on. The message is shown to the model, so it must hold no
    secrets; say what went wrong and what to tell the user."""


@dataclass(frozen=True)
class ToolContext:
    """What every tool receives. ``now`` is in the User Timezone ``calendar`` settled on when it
    was opened at the start of the run; neither changes during the run."""

    user_id: uuid.UUID
    session: AsyncSession
    calendar: UserCalendar
    now: datetime  # aware
    inbound_message_id: uuid.UUID
    # How ingestion steps a tool finishes (``assign_syllabus_course``) call the model.
    ingestion: IngestionLLM | None = None
    # Sessions of its own for a tool that runs queries side by side (``search_syllabus``).
    sessions: async_sessionmaker[AsyncSession] | None = None
    # How search_syllabus embeds the question; None when no VOYAGE_API_KEY is set (keyword only).
    voyage: VoyageClient | None = None

    @property
    def tz(self) -> ZoneInfo:
        """The User Timezone: the calendar's, the one source of truth."""
        return self.calendar.tz


@dataclass(frozen=True)
class ToolResult:
    content: str  # JSON text for the model
    is_error: bool = False


@dataclass(frozen=True)
class Tool[InputT: BaseModel]:
    name: str
    description: str
    input_model: type[InputT]
    handler: Callable[[ToolContext, InputT], Awaitable[dict[str, Any]]]

    def schema(self) -> dict[str, Any]:
        """The Anthropic tool definition, generated from the input model."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_model.model_json_schema(),
        }


class ToolRegistry:
    def __init__(self, tools: list[Tool[Any]]) -> None:
        names = [t.name for t in tools]
        if len(set(names)) != len(names):
            raise ValueError("duplicate tool name")
        self._tools = {t.name: t for t in tools}

    @property
    def tools(self) -> list[Tool[Any]]:
        return list(self._tools.values())

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    async def run(self, name: str, raw_input: Any, ctx: ToolContext) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return _error(f"Unknown tool {name!r}.")
        try:
            args = tool.input_model.model_validate(raw_input)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors()
            )
            return _error(f"Invalid input for {name}: {problems}")
        try:
            return ToolResult(json.dumps(await tool.handler(ctx, args)))
        except ToolError as exc:
            return _error(str(exc))
        except CalendarError as exc:
            return _error(
                f"Google Calendar is unreachable ({exc.reason}). Tell the user you could not "
                "read their calendar right now; do not guess at their events."
            )
        except GoogleAccessLost:
            raise  # not the model's to handle: the run ends and the user is asked to link again
        except Exception as exc:
            # Whatever it was, the model gets a generic error; only the class name is logged.
            logger.error("tool raised", extra={"tool": name, "error": type(exc).__name__})
            return _error(f"The {name} tool failed unexpectedly. Tell the user it did not work.")


def _error(message: str) -> ToolResult:
    return ToolResult(json.dumps({"error": message}), is_error=True)
