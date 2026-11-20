"""The ``update_preferences`` tool: today it sets the user's timezone."""

from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field
from sqlalchemy import update

from app.agent.tools import Tool, ToolContext, ToolError
from app.db.models import User


class UpdatePreferencesInput(BaseModel):
    timezone: str = Field(
        description=(
            "The user's timezone as an IANA name, e.g. 'America/New_York', 'Europe/London' or "
            "'Asia/Tokyo'. Work the name out from the city or zone the user gave."
        )
    )


def parse_timezone(name: str) -> ZoneInfo:
    """The zone for an IANA name; ValueError when it is not one."""
    candidate = name.strip()
    try:
        zone = ZoneInfo(candidate)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        raise ValueError(f"{candidate!r} is not an IANA timezone") from None
    if zone.key != candidate:  # e.g. a different spelling of a real file name
        raise ValueError(f"{candidate!r} is not an IANA timezone")
    return zone


async def update_preferences(ctx: ToolContext, args: UpdatePreferencesInput) -> dict[str, Any]:
    try:
        zone = parse_timezone(args.timezone)
    except ValueError:
        raise ToolError(
            "That is not a valid IANA timezone name (like 'America/New_York'). Ask the user for "
            "their city or timezone and try again; their timezone is unchanged."
        ) from None
    await ctx.session.execute(update(User).where(User.id == ctx.user_id).values(timezone=zone.key))
    await ctx.session.commit()  # durable now, even if the rest of the run fails
    ctx.tz = zone
    ctx.now = ctx.now.astimezone(zone)
    return {
        "timezone": zone.key,
        "local_time_now": ctx.now.isoformat(),
        "note": (
            "Saved. Dates in the system prompt were for the previous timezone; use the tools to "
            "resolve dates from here on."
        ),
    }


UPDATE_PREFERENCES = Tool(
    name="update_preferences",
    description=(
        "Save the user's timezone so that dates and times are read in it from now on. Use when "
        "the user says where they are or which timezone they want. Takes an IANA zone name."
    ),
    input_model=UpdatePreferencesInput,
    handler=update_preferences,
)
