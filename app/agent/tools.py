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

# The most items a list result holds (list_events, search_events, get_deadlines): the first ones in
# order, with ``truncated`` and a note telling the model to narrow the request. A result stays in
# the run's messages for every later call, so a wide read must not grow without bound (#62).
MAX_LISTED = 25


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
    # Whether a call writes, updates or deletes anything (a Deadline, Grade, Course, Calendar
    # Event, Syllabus or Pending Action, proposing, confirming and cancelling one included). The
    # evals count an unasked one as a Harmful Action.
    changes_state: bool

    def schema(self) -> dict[str, Any]:
        """The Anthropic tool definition, generated from the input model and trimmed."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": lean_schema(self.input_model.model_json_schema()),
        }


# Keywords whose value is one schema, a list of schemas, or a map of name to schema.
_SUBSCHEMA = ("items", "additionalProperties", "not")
_SUBSCHEMA_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")
_SUBSCHEMA_MAPS = ("properties", "$defs")


def lean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Pydantic's JSON schema without what only costs the model tokens.

    Drops each ``title`` (Pydantic's restatement of the field or class name), the null branch of
    an optional field's ``anyOf`` with its ``default: null`` (leaving it out of ``required``
    already says it is optional), and a ``discriminator`` (each ``oneOf`` branch's ``const``
    already names it). Every name, type, ``required`` list, ``enum``, ``const``, bound and
    description stays. Input is still validated against the Pydantic model, so what a tool
    accepts does not change.
    """
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in ("title", "discriminator"):
            continue
        if key in _SUBSCHEMA and isinstance(value, dict):
            out[key] = lean_schema(value)
        elif key in _SUBSCHEMA_LISTS:
            out[key] = [lean_schema(s) for s in value]
        elif key in _SUBSCHEMA_MAPS:
            out[key] = {name: lean_schema(s) for name, s in value.items()}
        else:
            out[key] = value
    branches = out.get("anyOf")
    if branches is not None:
        kept = [b for b in branches if b != {"type": "null"}]
        if len(kept) < len(branches):  # an optional field: the null branch goes
            if out.get("default", ...) is None:
                del out["default"]
            if len(kept) == 1:
                del out["anyOf"]
                # The field's own keywords (description, default) win over the branch's.
                out = {**kept[0], **out}
            else:
                out["anyOf"] = kept
    return out


class ToolRegistry:
    def __init__(self, tools: list[Tool[Any]]) -> None:
        names = [t.name for t in tools]
        if len(set(names)) != len(names):
            raise ValueError("duplicate tool name")
        self._tools = {t.name: t for t in tools}

    @property
    def tools(self) -> list[Tool[Any]]:
        return list(self._tools.values())

    @property
    def state_changing(self) -> set[str]:
        """The names of the tools that change state."""
        return {t.name for t in self._tools.values() if t.changes_state}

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
