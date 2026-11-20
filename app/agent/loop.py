"""The tool-calling loop, hand-written on Anthropic's native tool use.

Each iteration sends the system prompt, the conversation so far and every tool schema. Tool calls
are run and their results appended, then the model is called again. The loop ends on a final text
reply, or after ``MAX_ITERATIONS`` model calls with the fixed ``FALLBACK_REPLY``. An Anthropic
error or timeout ends it with the fallback too. Nothing the user or a tool said is logged.
"""

import logging
from typing import Any

import anthropic
import httpx

from app.agent.tools import ToolContext, ToolRegistry

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 8
MAX_TOKENS = 1024
FALLBACK_REPLY = "Sorry, I couldn't finish that. Please try again."


async def run_agent(
    *,
    client: anthropic.AsyncAnthropic,
    model: str,
    system: str,
    user_text: str,
    registry: ToolRegistry,
    ctx: ToolContext,
) -> str:
    """The agent's reply text for one user message."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_text}]
    schemas = registry.schemas()
    for iteration in range(1, MAX_ITERATIONS + 1):
        try:
            response = await client.messages.create(
                model=model,
                max_tokens=MAX_TOKENS,
                system=system,
                tools=schemas,  # type: ignore[arg-type]
                messages=messages,  # type: ignore[arg-type]
            )
        except (anthropic.AnthropicError, httpx.HTTPError) as exc:
            logger.error(
                "agent model call failed",
                extra={"iteration": iteration, "error": type(exc).__name__},
            )
            return FALLBACK_REPLY
        logger.info(
            "agent model call",
            extra={
                "iteration": iteration,
                "input_usage": response.usage.input_tokens,
                "output_usage": response.usage.output_tokens,
                "stop_reason": response.stop_reason,
            },
        )
        calls = [block for block in response.content if block.type == "tool_use"]
        if not calls:
            text = "\n".join(b.text for b in response.content if b.type == "text").strip()
            return text or FALLBACK_REPLY
        # Replay exactly what the model said (its text and its calls), with only the fields the
        # API accepts back, not whatever extras the SDK objects carry.
        replay: list[dict[str, Any]] = []
        for block in response.content:
            if block.type == "text":
                replay.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                replay.append(
                    {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
                )
        messages.append({"role": "assistant", "content": replay})
        results: list[dict[str, Any]] = []
        for call in calls:
            result = await registry.run(call.name, call.input, ctx)
            logger.info("agent tool call", extra={"tool": call.name, "is_error": result.is_error})
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": result.content,
                    "is_error": result.is_error,
                }
            )
        messages.append({"role": "user", "content": results})
    logger.warning("agent hit the iteration cap", extra={"max_iterations": MAX_ITERATIONS})
    return FALLBACK_REPLY
