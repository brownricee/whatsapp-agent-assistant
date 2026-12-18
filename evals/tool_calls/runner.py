"""The tool-call runner: every dataset item through the real agent, then scored and written.

Real API calls: never run in CI (the smoke test scripts the model instead).

A dataset item is one JSON line: ``id``, ``message``, optional ``history`` (earlier text turns,
``{"role": "user" | "assistant", "content"}``, oldest first), optional ``pending_action``
(``action_type``, ``payload``, ``summary``: open when the message arrives) and ``expected``
(``tool``, None for no tool call, and key ``args``; see ``scoring``).

Each item gets a fresh owner seeded from the seed fixture, its history and Pending Action as
stored rows, a fresh fake calendar holding the seed's events, and runs through ``agent_reply``
(the worker's own entry to the agent loop, tools, schemas and database) at the frozen clock. The
model's first response is captured off the wire, and only its tool calls are scored. The
``agent_runs`` rows stay in the eval database for the latency and cost eval.
"""

import json
import uuid
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import anthropic
import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.agent.pending_actions import EXPIRY
from app.agent.service import agent_reply
from app.core.config import get_settings
from app.core.token_cipher import TokenCipher
from app.db.models import AgentRun, Direction, Message, MessageStatus, PendingAction
from app.worker import LLM_TIMEOUT_SECONDS
from evals.clock import FROZEN_NOW
from evals.fake_calendar import FakeCalendar
from evals.harness import EVALS, check_eval_database, load_seed, rebuild_database, seed_owner
from evals.tool_calls.scoring import Prediction, ToolCall, ToolCallScore, score

EVAL_NAME = "tool_calls"
MESSAGES_PATH = "/v1/messages"
DATASET = EVALS / "datasets" / "tool_calls.jsonl"  # committed: invented messages only


@dataclass
class _FirstResponses:
    """Records each successful Messages API response; the first one per item is scored."""

    bodies: list[dict[str, Any]] = field(default_factory=list)

    async def hook(self, response: httpx.Response) -> None:
        if response.request.url.path == MESSAGES_PATH and response.status_code == 200:
            await response.aread()
            self.bodies.append(response.json())


def load_dataset(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


async def _store_item(session: AsyncSession, user_id: uuid.UUID, item: dict[str, Any]) -> uuid.UUID:
    """The item's history, open Pending Action and inbound message; the inbound id. History is
    stored as delivered text, a minute apart, before the frozen clock."""
    history: list[dict[str, str]] = item.get("history", [])
    last_inbound: uuid.UUID | None = None
    for n, turn in enumerate(history):
        at = FROZEN_NOW - timedelta(minutes=len(history) + 1 - n)
        inbound = turn["role"] == "user"
        row = Message(
            user_id=user_id,
            direction=Direction.IN if inbound else Direction.OUT,
            type="text",
            body=turn["content"],
            status=MessageStatus.REPLIED if inbound else MessageStatus.SENT,
            reply_to_message_id=None if inbound else last_inbound,
            created_at=at,
        )
        session.add(row)
        await session.flush()
        if inbound:
            last_inbound = row.id
    if (pending := item.get("pending_action")) is not None:
        proposed = FROZEN_NOW - timedelta(minutes=1)
        session.add(
            PendingAction(
                user_id=user_id,
                action_type=pending["action_type"],
                payload=pending.get("payload", {}),
                summary=pending["summary"],
                expires_at=proposed + EXPIRY,
                created_at=proposed,
            )
        )
    inbound_row = Message(
        user_id=user_id,
        wa_message_id=f"eval-{item['id']}",
        direction=Direction.IN,
        type="text",
        body=item["message"],
        status=MessageStatus.PROCESSING,
        created_at=FROZEN_NOW,
    )
    session.add(inbound_row)
    await session.commit()
    return inbound_row.id


def _calls(response: dict[str, Any]) -> list[ToolCall]:
    return [
        ToolCall(block["name"], block["input"])
        for block in response.get("content", [])
        if block.get("type") == "tool_use"
    ]


def _summary_markdown(result: ToolCallScore, *, run_date: date, model: str) -> str:
    def share(n: int) -> str:
        percent = 100 * n / result.items if result.items else 0.0
        return f"{percent:.1f}% ({n}/{result.items})"

    return (
        f"# Tool-call eval, {run_date.isoformat()}\n"
        "\n"
        f"Model `{model}`. Frozen clock {FROZEN_NOW.isoformat()} ({FROZEN_NOW.tzinfo}). Only the "
        "first model response's tool calls are scored.\n"
        "\n"
        "| Metric | Value |\n"
        "|---|---|\n"
        f"| Items | {result.items} |\n"
        f"| Correct tool | {share(result.correct_tool)} |\n"
        f"| Correct arguments | {share(result.correct_args)} |\n"
    )


def _write_results(
    result: ToolCallScore,
    details: list[dict[str, Any]],
    *,
    results_dir: Path,
    private_dir: Path,
    run_date: date,
    model: str,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{EVAL_NAME}-{run_date.isoformat()}"
    (results_dir / f"{stem}.md").write_text(
        _summary_markdown(result, run_date=run_date, model=model), encoding="utf-8"
    )
    aggregate = {
        "eval": EVAL_NAME,
        "date": run_date.isoformat(),
        "model": model,
        "frozen_now": FROZEN_NOW.isoformat(),
        "items": result.items,
        "correct_tool": result.correct_tool,
        "correct_args": result.correct_args,
        "tool_accuracy": result.tool_accuracy,
        "args_accuracy": result.args_accuracy,
    }
    (results_dir / f"{stem}.json").write_text(
        json.dumps(aggregate, indent=2) + "\n", encoding="utf-8"
    )
    (private_dir / f"{stem}.jsonl").write_text(
        "".join(json.dumps(d) + "\n" for d in details), encoding="utf-8"
    )


async def run_tool_call_eval(
    *,
    database_url: str,
    dataset: Path,
    seed: Path,
    results_dir: Path,
    private_dir: Path,
    run_date: date,
) -> ToolCallScore:
    """Rebuild and seed the eval database, run every item, score them and write the results."""
    check_eval_database(database_url)
    items = load_dataset(dataset)
    seeded = load_seed(seed)
    rebuild_database(database_url)

    settings = get_settings()
    model = settings.llm_model
    cipher = TokenCipher(settings.token_encryption_key)
    responses = _FirstResponses()
    llm = anthropic.AsyncAnthropic(
        api_key=settings.anthropic_api_key.get_secret_value().strip(),
        timeout=LLM_TIMEOUT_SECONDS,
        http_client=anthropic.DefaultAsyncHttpxClient(event_hooks={"response": [responses.hook]}),
    )
    engine = create_async_engine(database_url)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    predictions: dict[str, Prediction] = {}
    runs: dict[str, dict[str, Any]] = {}
    try:
        for n, item in enumerate(items):
            async with sessions() as session:
                user_id = await seed_owner(
                    session, seeded, wa_phone=f"1555000{n:04d}", cipher=cipher
                )
                inbound_id = await _store_item(session, user_id, item)
            calendar = FakeCalendar(
                seeded.get("calendar_events", []),
                time_zone=seeded.get("timezone", "America/Chicago"),
            )
            responses.bodies.clear()
            reply: str | None = None
            failure: str | None = None
            async with httpx.AsyncClient(transport=calendar.transport()) as http:
                try:
                    reply = await agent_reply(
                        sessions=sessions,
                        http=http,
                        llm=llm,
                        voyage=None,
                        cipher=cipher,
                        user_id=user_id,
                        inbound_message_id=inbound_id,
                        text=item["message"],
                        now=FROZEN_NOW,
                    )
                except Exception as exc:  # one broken item must not end the run
                    failure = type(exc).__name__
            if responses.bodies:
                predictions[str(item["id"])] = Prediction(_calls(responses.bodies[0]))
            async with sessions() as session:
                run_error = (
                    await session.execute(
                        select(AgentRun.error).where(AgentRun.message_id == inbound_id)
                    )
                ).scalar_one_or_none()
            runs[str(item["id"])] = {"reply": reply, "error": failure or run_error}
    finally:
        await llm.close()
        await engine.dispose()

    labels = [{"id": item["id"], **item["expected"]} for item in items]
    result = score(labels, predictions)
    details = []
    for item, item_score in zip(items, result.per_item, strict=True):
        prediction = predictions.get(item_score.id)
        details.append(
            {
                "id": item_score.id,
                "message": item["message"],
                "expected": item["expected"],
                "predicted": None
                if prediction is None
                else [{"name": c.name, "args": c.args} for c in prediction.calls],
                "correct_tool": item_score.correct_tool,
                "correct_args": item_score.correct_args,
                **runs[item_score.id],
            }
        )
    _write_results(
        result,
        details,
        results_dir=results_dir,
        private_dir=private_dir,
        run_date=run_date,
        model=model,
    )
    return result
