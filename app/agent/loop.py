"""The tool-calling loop, hand-written on Anthropic's native tool use.

Each iteration sends the system prompt, the history, the conversation so far and every tool
schema. The tools and the system prompt's rules are cached (the rules block carries the
breakpoint), and the request's automatic cache breakpoint falls on its last block, so each call
after the first in a run reads the one before it from the cache. The model's turn is sent back
unchanged (thinking blocks included), its tool calls are run and their results appended, then
the model is called again. The loop ends on a final text reply, or with the fixed
``FALLBACK_REPLY`` after ``MAX_ITERATIONS`` model calls or a reply cut off by ``MAX_TOKENS``.
An Anthropic error or timeout ends it with the fallback too. The returned ``AgentResult``
records the calls, usage and any error; the caller stores and logs it. Nothing the
user or a tool said is logged here.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import anthropic
import httpx
from anthropic.types import (
    CacheControlEphemeralParam,
    OutputConfigParam,
    TextBlockParam,
    ThinkingConfigAdaptiveParam,
)

from app.agent.tools import ToolContext, ToolRegistry
from app.core.llm_usage import input_usage
from app.integrations.google_calendar import GoogleAccessLost

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 8
# Thinking stays on (adaptive) at medium effort, the same on every call so cache reads go on;
# thinking counts against MAX_TOKENS, which leaves room for it plus a tool call or reply.
# DECISIONS.md (#63) has the reasoning.
THINKING: ThinkingConfigAdaptiveParam = {"type": "adaptive"}
OUTPUT_CONFIG: OutputConfigParam = {"effort": "medium"}
MAX_TOKENS = 8000
FALLBACK_REPLY = "Sorry, I couldn't finish that. Please try again."
# How much of a tool result is kept in the run record (the model saw all of it).
RESULT_PREVIEW_CHARS = 200
# The request's automatic breakpoint: it falls on the last block, caching this call's prefix.
CACHE_LAST_BLOCK: CacheControlEphemeralParam = {"type": "ephemeral"}

# ``AgentResult.error`` for the runs that ended in the fallback without an exception.
ERROR_ITERATION_CAP = "iteration_cap"
ERROR_EMPTY_REPLY = "empty_reply"
ERROR_MAX_TOKENS = "max_tokens"  # a reply cut off by ``MAX_TOKENS``: none of it is used
ERROR_ACCESS_LOST = "google_access_lost"  # the run ended on ``GoogleAccessLost``


@dataclass
class AgentResult:
    """The reply text and what the run cost, for the ``agent_runs`` row and the log line."""

    reply: str = FALLBACK_REPLY
    iterations: int = 0
    # {name, input, ok, result (shortened), result_chars (full length), latency_ms} per tool
    # call, in order.
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0  # every input token, cached or not (see ``app.core.llm_usage``)
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    error: str | None = None  # None for a run that ended in a real reply


async def run_agent(
    *,
    client: anthropic.AsyncAnthropic,
    model: str,
    system: list[TextBlockParam],
    history: list[dict[str, Any]],
    user_text: str,
    registry: ToolRegistry,
    ctx: ToolContext,
) -> AgentResult:
    """Run the agent for one user message. ``system`` is ``build_system_prompt``'s blocks;
    ``history`` is earlier text turns, oldest first."""
    started = time.monotonic()
    result = AgentResult()
    try:
        await _loop(client, model, system, history, user_text, registry, ctx, result)
    except GoogleAccessLost:
        result.error = ERROR_ACCESS_LOST  # the caller records the run, then ends it
    finally:
        result.latency_ms = int((time.monotonic() - started) * 1000)
    return result


async def _loop(
    client: anthropic.AsyncAnthropic,
    model: str,
    system: list[TextBlockParam],
    history: list[dict[str, Any]],
    user_text: str,
    registry: ToolRegistry,
    ctx: ToolContext,
    result: AgentResult,
) -> None:
    messages: list[dict[str, Any]] = [*history, {"role": "user", "content": user_text}]
    schemas = registry.schemas()
    for iteration in range(1, MAX_ITERATIONS + 1):
        result.iterations = iteration
        try:
            response = await client.messages.create(
                model=model,
                max_tokens=MAX_TOKENS,
                thinking=THINKING,
                output_config=OUTPUT_CONFIG,
                system=system,
                tools=schemas,  # type: ignore[arg-type]
                messages=messages,  # type: ignore[arg-type]
                cache_control=CACHE_LAST_BLOCK,
            )
        except (anthropic.AnthropicError, httpx.HTTPError) as exc:
            logger.error(
                "agent model call failed",
                extra={"iteration": iteration, "error": type(exc).__name__},
            )
            result.error = type(exc).__name__
            return
        usage = input_usage(response.usage)
        result.input_tokens += usage.total
        result.cache_read_tokens += usage.cache_read
        result.cache_write_tokens += usage.cache_write
        result.output_tokens += response.usage.output_tokens
        if response.stop_reason == "max_tokens":
            # Cut off: its text may be half a sentence and its last tool call half an input.
            logger.warning("agent reply hit max_tokens", extra={"iteration": iteration})
            result.error = ERROR_MAX_TOKENS
            return
        calls = [block for block in response.content if block.type == "tool_use"]
        if not calls:
            text = "\n".join(b.text for b in response.content if b.type == "text").strip()
            if text:
                result.reply = text
            else:
                result.error = ERROR_EMPTY_REPLY
            return
        # Send the turn back exactly as it came, every block in order: thinking and
        # redacted_thinking with their signatures, text and tool calls. The SDK serializes its
        # own block objects with only the fields the response set, and the API rejects an
        # edited assistant turn.
        messages.append({"role": "assistant", "content": response.content})
        results: list[dict[str, Any]] = []
        for call in calls:
            call_started = time.monotonic()
            outcome = await registry.run(call.name, call.input, ctx)
            result.tool_calls.append(
                {
                    "name": call.name,
                    "input": call.input,
                    "ok": not outcome.is_error,
                    "result": outcome.content[:RESULT_PREVIEW_CHARS],
                    "result_chars": len(outcome.content),
                    "latency_ms": int((time.monotonic() - call_started) * 1000),
                }
            )
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": outcome.content,
                    "is_error": outcome.is_error,
                }
            )
        messages.append({"role": "user", "content": results})
    logger.warning("agent hit the iteration cap", extra={"max_iterations": MAX_ITERATIONS})
    result.error = ERROR_ITERATION_CAP
