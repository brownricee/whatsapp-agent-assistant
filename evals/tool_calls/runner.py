"""The tool-call runner: every dataset item through the real agent, then scored and written.

Real API calls: never run in CI (the smoke test scripts the model instead).

Each JSON line includes ``split`` (dev or test), ``source`` (owner or claude),
``id``, ``message``, optional ``history`` (earlier text turns,
``{"role": "user" | "assistant", "content"}``, oldest first), optional ``pending_action``
(``action_type``, ``payload``, ``summary``: open when the message arrives), optional ``seed``
(state added to the seed fixture for this item only; see ``harness``), optional
``after_lookups`` (read-only tools the model may call before the scored response) and
``expected`` (``tool``, None for no tool call, and key ``args``; see ``scoring``).

The scored response is the model's first one that calls a tool not in ``after_lookups``, or
calls none: by default its first response. ``after_lookups`` is for a tool that takes an id or
name the model must look up first (``update_event`` after ``search_events``, ``remove_deadline``
after ``get_deadlines``, ``record_grade`` after ``get_grading_scheme``). History reaches the
model as text only, so no earlier turn can hand it the id. A model that skips the lookup is
scored on its first response, and one that looks up twice on the response after both.

An id that only exists once seeded is written as a reference, a whole string
``{deadline:<title>}``, ``{course:<code>}`` or ``{syllabus:<filename>}``, in ``expected`` args
and in the Pending Action's payload; each is resolved to the id seeded for the item.

Each item gets a fresh owner seeded from the seed fixture and its own extras, its history and
Pending Action as stored rows, a fresh fake calendar holding the seed's events, and runs through
``agent_reply`` (the worker's own entry to the agent loop, tools, schemas and database) at the
frozen clock. Every model response is captured off the wire, and only the tool calls of the
scored one count. The ``agent_runs`` rows stay in the eval database for the latency and
cost eval.
"""

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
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
from app.db.models import AgentRun, AgentRunKind, Direction, Message, MessageStatus, PendingAction
from app.worker import LLM_TIMEOUT_SECONDS
from evals.clock import FROZEN_NOW
from evals.fake_calendar import FakeCalendar
from evals.harness import (
    EVALS,
    check_eval_database,
    load_seed,
    merge_seed,
    rebuild_database,
    seed_owner,
    seeded_refs,
    share,
)
from evals.splits import LOCK, Split, load_split, result_stem
from evals.tool_calls.scoring import Prediction, Tally, ToolCall, ToolCallScore, score

EVAL_NAME = "tool_calls"
MESSAGES_PATH = "/v1/messages"
DATASET = EVALS / "datasets" / "tool_calls.jsonl"  # committed: invented messages only
_REFERENCE = re.compile(r"^\{((?:deadline|course|syllabus):.+)\}$")
NO_TOOL = "(no tool)"  # how the summary names the items expecting no tool call
UNTAGGED = "(untagged)"  # how the summary names items with no source


@dataclass
class _Responses:
    """Records each successful Messages API response, in order; the item names the one scored."""

    bodies: list[dict[str, Any]] = field(default_factory=list)

    async def hook(self, response: httpx.Response) -> None:
        if response.request.url.path == MESSAGES_PATH and response.status_code == 200:
            await response.aread()
            self.bodies.append(response.json())


def resolve_refs(value: Any, refs: dict[str, str]) -> Any:
    """``value`` with every reference string (``{deadline:Midterm 2}``) replaced by its id, at
    any depth. ``KeyError`` for a reference nothing seeded answers to."""
    if isinstance(value, str) and (match := _REFERENCE.match(value)) is not None:
        if match[1] not in refs:
            raise KeyError(f"no seeded row answers to {value!r}")
        return refs[match[1]]
    if isinstance(value, dict):
        return {k: resolve_refs(v, refs) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_refs(v, refs) for v in value]
    return value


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


def scored_response(
    bodies: list[dict[str, Any]], after_lookups: list[str]
) -> tuple[int, list[ToolCall]] | None:
    """The scored response, 1-based, and its tool calls: the first that calls a tool not in
    ``after_lookups``, or none. None when there is no such response (the run failed first)."""
    for n, body in enumerate(bodies, start=1):
        calls = _calls(body)
        if not calls or any(call.name not in after_lookups for call in calls):
            return n, calls
    return None


def _calls(response: dict[str, Any]) -> list[ToolCall]:
    return [
        ToolCall(block["name"], block["input"])
        for block in response.get("content", [])
        if block.get("type") == "tool_use"
    ]


def _named(groups: dict[str | None, Tally], none: str) -> dict[str, Tally]:
    """The counts by group name, ``none`` naming the None group, sorted by name."""
    return dict(sorted({name or none: tally for name, tally in groups.items()}.items()))


def _tallies(result: ToolCallScore) -> dict[str, Tally]:
    """The per-tool counts, by tool name (``NO_TOOL`` for none)."""
    return _named(result.by_tool, NO_TOOL)


def _source_tallies(result: ToolCallScore) -> dict[str, Tally]:
    """The per-source counts (``UNTAGGED`` for none)."""
    return _named(result.by_source, UNTAGGED)


def _table(heading: str, tallies: dict[str, Tally]) -> str:
    rows = "".join(
        f"| {name} | {t.items} | {share(t.correct_tool, t.items)} | "
        f"{share(t.correct_args, t.items)} | {share(t.exact_call, t.items)} | "
        f"{share(t.harmful, t.items)} |\n"
        for name, t in tallies.items()
    )
    return (
        f"| {heading} | Items | Correct tool | Correct arguments | Exact call | Harmful Action |\n"
        "|---|---|---|---|---|---|\n"
        f"{rows}"
    )


def _summary_markdown(
    result: ToolCallScore, *, split: Split, run_date: date, model: str, label: str | None
) -> str:
    return (
        f"# Tool-call eval, {run_date.isoformat()}\n"
        f"\nSplit: {split}\n\n"
        + (f"**{label}.**\n\n" if label else "")
        + f"Model `{model}`. Frozen clock {FROZEN_NOW.isoformat()} ({FROZEN_NOW.tzinfo}). Only the "
        "tool calls of one response per item are scored: the first, or for a tool that needs "
        "an id or name looked up, the first after the lookups. Correct tool and correct "
        "arguments are lenient (any call may be the expected one). Exact call also allows no "
        "other state-changing call; a Harmful Action is a state-changing call that is not the "
        "expected one.\n"
        "\n"
        "| Metric | Value |\n"
        "|---|---|\n"
        f"| Items | {result.items} |\n"
        f"| Correct tool | {share(result.correct_tool, result.items)} |\n"
        f"| Correct arguments | {share(result.correct_args, result.items)} |\n"
        f"| Exact call | {share(result.exact_call, result.items)} |\n"
        f"| Harmful Action rate | {share(result.harmful, result.items)} |\n"
        "\n"
        "## By expected tool\n"
        "\n"
        f"{_table('Tool', _tallies(result))}"
        "\n"
        "## By source\n"
        "\n"
        f"{_table('Source', _source_tallies(result))}"
    )


def _write_results(
    result: ToolCallScore,
    details: list[dict[str, Any]],
    *,
    split: Split,
    results_dir: Path,
    private_dir: Path,
    run_date: date,
    model: str,
    label: str | None,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    stem = result_stem(EVAL_NAME, run_date, split)
    (results_dir / f"{stem}.md").write_text(
        _summary_markdown(result, split=split, run_date=run_date, model=model, label=label),
        encoding="utf-8",
    )
    aggregate = {
        "eval": EVAL_NAME,
        "split": split,
        "date": run_date.isoformat(),
        **({"label": label} if label else {}),
        "model": model,
        "frozen_now": FROZEN_NOW.isoformat(),
        "items": result.items,
        "correct_tool": result.correct_tool,
        "correct_args": result.correct_args,
        "tool_accuracy": result.tool_accuracy,
        "args_accuracy": result.args_accuracy,
        "exact_call": result.exact_call,
        "harmful": result.harmful,
        "exact_call_rate": result.exact_call_rate,
        "harmful_rate": result.harmful_rate,
        "by_tool": {tool: asdict(tally) for tool, tally in _tallies(result).items()},
        "by_source": {src: asdict(tally) for src, tally in _source_tallies(result).items()},
    }
    (results_dir / f"{stem}.json").write_text(
        json.dumps(aggregate, indent=2) + "\n", encoding="utf-8"
    )
    (private_dir / f"{stem}.jsonl").write_text(
        "".join(json.dumps(dict(d, split=split)) + "\n" for d in details), encoding="utf-8"
    )


async def run_tool_call_eval(
    *,
    database_url: str,
    dataset: Path,
    split: Split = "dev",
    lock: Path = LOCK,
    seed: Path,
    results_dir: Path,
    private_dir: Path,
    run_date: date,
    label: str | None = None,
) -> ToolCallScore:
    """Rebuild and seed the eval database, run every item, score them and write the results.
    ``label`` (e.g. "Baseline for #61") heads the summary and is kept in the aggregate."""
    check_eval_database(database_url)
    items = load_split(dataset, split, load_dataset, lock)
    if not items:
        raise ValueError(f"Empty {split} tool-call dataset")
    seeded = load_seed(seed)
    rebuild_database(database_url)

    settings = get_settings()
    model = settings.llm_model
    cipher = TokenCipher(settings.token_encryption_key)
    responses = _Responses()
    llm = anthropic.AsyncAnthropic(
        api_key=settings.anthropic_api_key.get_secret_value().strip(),
        timeout=LLM_TIMEOUT_SECONDS,
        http_client=anthropic.DefaultAsyncHttpxClient(event_hooks={"response": [responses.hook]}),
    )
    engine = create_async_engine(database_url)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    predictions: dict[str, Prediction] = {}
    runs: dict[str, dict[str, Any]] = {}
    expected: dict[str, dict[str, Any]] = {}  # each item's label, references resolved
    scored_at: dict[str, int] = {}  # which response was scored, 1-based
    try:
        for n, item in enumerate(items):
            item_seed = merge_seed(seeded, item.get("seed"))
            async with sessions() as session:
                user_id = await seed_owner(
                    session, item_seed, wa_phone=f"1555000{n:04d}", cipher=cipher
                )
                refs = await seeded_refs(session, user_id)
                item = resolve_refs(item, refs)
                inbound_id = await _store_item(session, user_id, item)
            expected[str(item["id"])] = item["expected"]
            calendar = FakeCalendar(
                item_seed.get("calendar_events", []),
                time_zone=item_seed.get("timezone", "America/Chicago"),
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
            found = scored_response(responses.bodies, item.get("after_lookups", []))
            if found is not None:
                scored_at[str(item["id"])], calls = found
                predictions[str(item["id"])] = Prediction(calls)
            async with sessions() as session:
                run_error = (
                    await session.execute(
                        select(AgentRun.error).where(
                            AgentRun.message_id == inbound_id,
                            AgentRun.kind == AgentRunKind.AGENT,  # not a Syllabus's ingestion
                        )
                    )
                ).scalar_one_or_none()
            runs[str(item["id"])] = {"reply": reply, "error": failure or run_error}
    finally:
        await llm.close()
        await engine.dispose()

    labels = [
        {"id": item["id"], "source": item.get("source"), **expected[str(item["id"])]}
        for item in items
    ]
    result = score(labels, predictions)
    details = []
    for item, item_score in zip(items, result.per_item, strict=True):
        prediction = predictions.get(item_score.id)
        details.append(
            {
                "id": item_score.id,
                "message": item["message"],
                "scored_response": scored_at.get(item_score.id),
                "expected": expected[item_score.id],
                "predicted": None
                if prediction is None
                else [{"name": c.name, "args": c.args} for c in prediction.calls],
                "correct_tool": item_score.correct_tool,
                "correct_args": item_score.correct_args,
                "exact_call": item_score.exact_call,
                "harmful": item_score.harmful,
                **runs[item_score.id],
            }
        )
    _write_results(
        result,
        details,
        split=split,
        results_dir=results_dir,
        private_dir=private_dir,
        run_date=run_date,
        model=model,
        label=label,
    )
    return result
