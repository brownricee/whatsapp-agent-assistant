"""One forced tool call whose input schema is a Pydantic model: how ingestion asks the LLM for
structured output (course detection, structured extraction).

The model must call the one tool; its input is validated by the model class. An answer that does
not validate is retried once; an unreachable API is not. Every call is an ``agent_runs`` row with
``kind = ingestion`` (tokens and latency for the cost evals), written in its own transaction so a
failed ingestion still leaves its trace.
"""

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import anthropic
import httpx
from pydantic import BaseModel, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import AgentRun, AgentRunKind

logger = logging.getLogger(__name__)

ATTEMPTS = 2  # the first call and one retry when the answer does not validate
INVALID_ANSWER = "invalid_answer"


class ForcedCallFailed(Exception):
    """The model could not be reached, or never gave a valid answer."""


@dataclass(frozen=True)
class IngestionLLM:
    """What an ingestion step needs to call the model: the client, ``LLM_MODEL``, and where its
    ``agent_runs`` rows go (their own transactions, for the inbound message being handled)."""

    client: anthropic.AsyncAnthropic
    model: str
    sessions: async_sessionmaker[AsyncSession]
    message_id: uuid.UUID


@dataclass(frozen=True)
class ForcedTool[OutputT: BaseModel]:
    """The tool the model is made to call, and the model its input must validate as."""

    name: str
    description: str
    output_model: type[OutputT]
    system: str
    max_tokens: int


@dataclass
class _Attempt:
    started: float = field(default_factory=time.monotonic)
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    @property
    def latency_ms(self) -> int:
        return int((time.monotonic() - self.started) * 1000)


async def forced_tool_call[OutputT: BaseModel](
    tool: ForcedTool[OutputT],
    *,
    llm: anthropic.AsyncAnthropic,
    model: str,
    sessions: async_sessionmaker[AsyncSession],
    user_id: uuid.UUID,
    message_id: uuid.UUID,
    text: str,
) -> OutputT:
    """The validated answer for ``text``; raises ``ForcedCallFailed`` after the retry."""
    for attempt_number in range(1, ATTEMPTS + 1):
        attempt = _Attempt()
        try:
            answer = await _call(tool, llm, model, text, attempt)
        except ForcedCallFailed:
            await _record(sessions, user_id, message_id, model, attempt)
            if attempt_number == ATTEMPTS or attempt.error != INVALID_ANSWER:
                raise
            continue
        await _record(sessions, user_id, message_id, model, attempt)
        return answer
    raise ForcedCallFailed  # pragma: no cover  (the loop always returns or raises)


async def _call[OutputT: BaseModel](
    tool: ForcedTool[OutputT],
    llm: anthropic.AsyncAnthropic,
    model: str,
    text: str,
    attempt: _Attempt,
) -> OutputT:
    try:
        response = await llm.messages.create(
            model=model,
            max_tokens=tool.max_tokens,
            system=tool.system,
            tools=[
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.output_model.model_json_schema(),
                }
            ],
            tool_choice={"type": "tool", "name": tool.name},
            messages=[{"role": "user", "content": text}],
        )
    except (anthropic.AnthropicError, httpx.HTTPError) as exc:
        attempt.error = type(exc).__name__
        logger.error("ingestion call failed", extra={"tool": tool.name, "error": attempt.error})
        raise ForcedCallFailed from None
    attempt.input_tokens = response.usage.input_tokens
    attempt.output_tokens = response.usage.output_tokens
    call = next((b for b in response.content if b.type == "tool_use"), None)
    if call is None:
        attempt.error = INVALID_ANSWER
        raise ForcedCallFailed
    try:
        answer = tool.output_model.model_validate(call.input)
    except ValidationError:
        attempt.error = INVALID_ANSWER
        attempt.tool_calls.append({"name": tool.name, "ok": False})
        raise ForcedCallFailed from None
    attempt.tool_calls.append(
        {"name": tool.name, "ok": True, "result": answer.model_dump(mode="json")}
    )
    return answer


async def _record(
    sessions: async_sessionmaker[AsyncSession],
    user_id: uuid.UUID,
    message_id: uuid.UUID,
    model: str,
    attempt: _Attempt,
) -> None:
    async with sessions() as session, session.begin():
        session.add(
            AgentRun(
                user_id=user_id,
                message_id=message_id,
                kind=AgentRunKind.INGESTION,
                model=model,
                iterations=1,
                tool_calls=attempt.tool_calls,
                input_tokens=attempt.input_tokens,
                output_tokens=attempt.output_tokens,
                latency_ms=attempt.latency_ms,
                error=attempt.error,
            )
        )
