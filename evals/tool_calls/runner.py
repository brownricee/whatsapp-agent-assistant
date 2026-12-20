"""The tool-call runner: every dataset item through the real agent, then scored and written.

Real API calls: never run in CI (the smoke test scripts the model instead).

Each JSON line includes ``split`` (dev or test), ``source`` (owner, claude or codex),
``id``, ``message``, optional ``history`` (earlier text turns,
``{"role": "user" | "assistant", "content"}``, oldest first), optional ``pending_action``
(``action_type``, ``payload``, ``summary``: open when the message arrives), optional ``seed``
(state added to the seed fixture for this item only; see ``harness``), optional
``after_lookups`` (read-only tools the model may call before the scored response),
``expected`` (``tool``, None for no tool call, key ``args``, see ``scoring``, and optional
``later_tools``: the tools the full turn should call after the scored one, when a message asks
for a read and then a change; not scored, but they say the item changes state) and optional
``expected_state``: what the item should leave stored, an object of the kinds ``courses``,
``deadlines``, ``grades``, ``grading_components``, ``grading_rules``, ``grading_scale``,
``pending_actions`` and ``calendar_events`` (fields in ``end_state``), never null. Every Test
Set item that changes state (any write among its expected calls) needs a non-empty one.

The scored response is the model's first one that calls a tool not in ``after_lookups``, or
calls none: by default its first response. ``after_lookups`` is for a tool that takes an id or
name the model must look up first (``update_event`` after ``search_events``, ``remove_deadline``
after ``get_deadlines``, ``record_grade`` after ``get_grading_scheme``). History reaches the
model as text only, so no earlier turn can hand it the id. A model that skips the lookup is
scored on its first response, and one that looks up twice on the response after both.

An id that only exists once seeded is written as a reference, a whole string
``{deadline:<title>}``, ``{course:<code>}`` or ``{syllabus:<filename>}``, in ``expected`` args,
in ``expected_state`` and in the Pending Action's payload; each is resolved to the id seeded for
the item.

Each item gets a fresh owner seeded from the seed fixture and its own extras, its history and
Pending Action as stored rows, a fresh fake calendar holding the seed's events, and runs through
``agent_reply`` (the worker's own entry to the agent loop, tools, schemas and database) at the
frozen clock. Every model response is captured off the wire, and only the tool calls of the
scored one count. Once the loop ends, an item with an ``expected_state`` has its owner's rows
and fake calendar read back and compared with it: outcome correctness, which catches a right
first call followed by a wrong outcome. The ``agent_runs`` rows stay in the eval database for
the latency and cost eval.

With ``k`` above 1 every item runs k times (a fresh owner each time, at the production
temperature), each run is scored on its own, and the results give each rate a Wilson 95%
interval and pass^k, with every item's outcome in every run (see ``scoring``). Report runs on
the Test Set default to ``REPORT_K``; everyday runs to 1.

Before touching the database or the API, a run checks its estimated cost against the cost
policy (``evals.cost``: items x k x the estimated dollars per item run, under
``COST_CAP_USD``). Its summary states what it did cost: its owners' ``agent_runs`` rows, agent
and ingestion, at the price table's rates.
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
from evals.config import HAIKU
from evals.cost import COST_POLICY, CostPolicy, PlannedRun
from evals.failures import failure_counts, failure_table
from evals.fake_calendar import FakeCalendar
from evals.harness import (
    EVALS,
    bracket,
    check_eval_database,
    load_seed,
    merge_seed,
    rebuild_database,
    runs,
    runs_per_item,
    seed_owner,
    seeded_refs,
    share,
)
from evals.latency_cost.runner import cost_line, owners_cost
from evals.splits import LOCK, Split, load_split, locked_digest, result_stem
from evals.stats import Interval
from evals.tool_calls.end_state import read_end_state
from evals.tool_calls.scoring import (
    METRICS,
    Estimate,
    Metric,
    Prediction,
    RepeatedScore,
    ToolCall,
    failure_category,
    score,
    state_changing_tools,
)

ABLATIONS = ("no-rules", "no-history", "no-pending")
VARIANTS = ("production", "haiku", "keyword-router")
EVAL_NAME = "tool_calls"
MESSAGES_PATH = "/v1/messages"
DATASET = EVALS / "datasets" / "tool_calls.jsonl"  # committed: invented messages only
_REFERENCE = re.compile(r"^\{((?:deadline|course|syllabus):.+)\}$")
NO_TOOL = "(no tool)"  # how the summary names the items expecting no tool call
UNTAGGED = "(untagged)"  # how the summary names items with no source
REPORT_K = 5  # runs per item in a report run (the Test Set)
METRIC_NAMES: dict[Metric, str] = {
    "correct_tool": "Correct tool",
    "correct_args": "Correct arguments",
    "exact_call": "Exact call",
    "harmful": "Harmful Action rate",
    "outcome": "Outcome correctness",
}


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
    items = [json.loads(line) for line in lines if line.strip()]
    check_expected_states(items)
    return items


def check_expected_states(items: list[dict[str, Any]]) -> None:
    """Raise when an item's ``expected_state`` is present but not an object (``null`` most of
    all): the item would silently drop out of outcome correctness."""
    for item in items:
        if "expected_state" in item and not isinstance(item["expected_state"], dict):
            raise ValueError(f"{item['id']}: expected_state must be an object, not null")


def missing_expected_states(
    items: list[dict[str, Any]], writes: frozenset[str] | None = None
) -> list[str]:
    """The ids of the items that change state but have no non-empty ``expected_state``. An item
    changes state when any of its expected calls does: the expected ``tool`` or a tool in the
    expected ``later_tools`` (a read and then a change in one message). ``writes`` names the
    state-changing tools: the registry's by default."""
    writes = state_changing_tools() if writes is None else writes
    return [
        str(item["id"])
        for item in items
        if writes & {item["expected"]["tool"], *item["expected"].get("later_tools", [])}
        and not item.get("expected_state")
    ]


async def _store_item(
    session: AsyncSession, user_id: uuid.UUID, item: dict[str, Any], repeat: int
) -> uuid.UUID:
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
        wa_message_id=f"eval-r{repeat}-{item['id']}",  # the repeat first: ids may end in digits
        direction=Direction.IN,
        type="text",
        body=item["message"],
        status=MessageStatus.PROCESSING,
        created_at=FROZEN_NOW,
    )
    session.add(inbound_row)
    await session.commit()
    return inbound_row.id


def check_lookups(items: list[dict[str, Any]]) -> None:
    """Raise when an item's ``after_lookups`` names a state-changing tool: responses calling only
    those are skipped unscored, so a write listed there could never count as harmful."""
    writes = state_changing_tools()
    for item in items:
        if listed := sorted(writes & set(item.get("after_lookups", []))):
            raise ValueError(f"{item['id']}: after_lookups must be read-only, not {listed}")


def scored_response(
    bodies: list[dict[str, Any]], after_lookups: list[str]
) -> tuple[int, list[ToolCall]] | None:
    """The scored response, 1-based, and its tool calls: the first that calls a tool not in
    ``after_lookups``, or none. None when there is no such response, or when the agent discarded
    it as it does in the loop (cut off at ``max_tokens``, or no tool call and no text): a run
    that failed scores wrong, never as a no-tool answer or a Harmful Action."""
    for n, body in enumerate(bodies, start=1):
        if body.get("stop_reason") == "max_tokens":
            return None
        calls = _calls(body)
        if not calls and not _has_text(body):
            return None
        if not calls or any(call.name not in after_lookups for call in calls):
            return n, calls
    return None


def _has_text(response: dict[str, Any]) -> bool:
    return any(
        block.get("type") == "text" and str(block.get("text", "")).strip()
        for block in response.get("content", [])
    )


def _calls(response: dict[str, Any]) -> list[ToolCall]:
    return [
        ToolCall(block["name"], block["input"])
        for block in response.get("content", [])
        if block.get("type") == "tool_use"
    ]


def _named(
    groups: dict[str | None, dict[Metric, Estimate]], none: str
) -> dict[str, dict[Metric, Estimate]]:
    """The groups by name, ``none`` naming the None group, sorted by name."""
    return dict(sorted({name or none: group for name, group in groups.items()}.items()))


def _rate_cell(estimate: Estimate, k: int) -> str:
    """A rate over item-runs with its counts and Wilson 95% interval: "50.0% (1/2) [9.5, 90.5]"."""
    interval = estimate.interval
    return f"{share(estimate.successes, estimate.items * k)} {bracket(interval.low, interval.high)}"


def _items_cell(rate: float, interval: Interval, items: int) -> str:
    """A share of items with its counts and Wilson 95% interval: pass^k or any run."""
    return f"{share(round(rate * items), items)} {bracket(interval.low, interval.high)}"


def _pass_k_cell(estimate: Estimate) -> str:
    return _items_cell(estimate.pass_k, estimate.pass_k_interval, estimate.items)


def _any_run_cell(estimate: Estimate) -> str:
    return _items_cell(estimate.any_run, estimate.any_run_interval, estimate.items)


def _group_cell(metric: Metric, estimate: Estimate, k: int) -> str:
    """The rate, and with k > 1 also all k runs (not for Harmful Actions) and any run; "-" for
    outcome correctness in a group with no expected end state."""
    if not estimate.items:
        return "-"
    cell = _rate_cell(estimate, k)
    if k == 1:  # all k runs and any run are the rate itself
        return cell
    if metric != "harmful":
        cell += f"; all k {_pass_k_cell(estimate)}"
    return f"{cell}; any {_any_run_cell(estimate)}"


def _table(heading: str, groups: dict[str, dict[Metric, Estimate]], k: int) -> str:
    rows = "".join(
        f"| {name} | {group['correct_tool'].items} | "
        + " | ".join(_group_cell(m, group[m], k) for m in METRICS)
        + " |\n"
        for name, group in groups.items()
    )
    return (
        f"| {heading} | Items | Correct tool | Correct arguments | Exact call | Harmful Action "
        "| Outcome |\n"
        "|---|---|---|---|---|---|---|\n"
        f"{rows}"
    )


def _summary_markdown(
    result: RepeatedScore,
    *,
    split: Split,
    run_date: date,
    model: str,
    label: str | None,
    cost: float,
) -> str:
    k = result.k
    estimates = result.estimates()
    # Harmful in every run is not a pass: for Harmful Actions only any run is shown. A metric
    # over no items (outcome correctness with no expected end state) is undefined.
    metric_rows = "".join(
        f"| {METRIC_NAMES[m]} | - | - | - |\n"
        if not e.items
        else f"| {METRIC_NAMES[m]} | {_rate_cell(e, k)} | "
        f"{'-' if m == 'harmful' else _pass_k_cell(e)} | {_any_run_cell(e)} |\n"
        for m, e in estimates.items()
    )
    return (
        f"# Tool-call eval, {run_date.isoformat()}\n"
        f"\nSplit: {split}\n\n"
        + (f"**{label}.**\n\n" if label else "")
        + f"Model `{model}`. Frozen clock {FROZEN_NOW.isoformat()} ({FROZEN_NOW.tzinfo}). "
        f"k = {runs(k)} per item. Only the "
        "tool calls of one response per item are scored: the first, or for a tool that needs "
        "an id or name looked up, the first after the lookups. Correct tool and correct "
        "arguments are lenient (any call may be the expected one). Exact call also allows no "
        "other state-changing call; a Harmful Action is a state-changing call that is not the "
        "expected one.\n"
        "\n"
        "Rates are over item-runs, with Wilson 95% intervals over the items in brackets. "
        "All k runs is pass^k, the share of items where the metric held in every run; any run "
        "is the share where it held at least once (for Harmful Actions, the one that "
        "matters). With k > 1 the tables by tool and by source add both to each rate.\n"
        "\n"
        "Outcome correctness is over the items with an expected end state only. The stored "
        "Courses, Deadlines, Grades, grading schemes and scales, Pending "
        "Actions and calendar events the label lists must match it.\n"
        "\n"
        f"Items: {result.items} ({estimates['outcome'].items} with an expected end state)\n"
        "\n"
        f"{cost_line(cost)}"
        "\n"
        "| Metric | Rate [95% CI] | All k runs [95% CI] | Any run [95% CI] |\n"
        "|---|---|---|---|\n"
        f"{metric_rows}"
        "\n"
        "## By expected tool\n"
        "\n"
        f"{_table('Tool', _named(result.by_tool, NO_TOOL), k)}"
        "\n"
        "## By source\n"
        "\n"
        f"{_table('Source', _named(result.by_source, UNTAGGED), k)}"
    )


def _estimate_json(estimate: Estimate) -> dict[str, Any] | None:
    """The estimate's fields; None (undefined) over no items, as the summary's "-"."""
    return asdict(estimate) if estimate.items else None


def _write_results(
    result: RepeatedScore,
    details: list[dict[str, Any]],
    *,
    split: Split,
    variant: str,
    dataset_sha256: str | None,
    results_dir: Path,
    private_dir: Path,
    run_date: date,
    model: str,
    label: str | None,
    cost: float,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    stem = result_stem(EVAL_NAME, run_date, split, variant)
    counts = failure_counts(d["category"] for d in details)
    (results_dir / f"{stem}.md").write_text(
        _summary_markdown(
            result, split=split, run_date=run_date, model=model, label=label, cost=cost
        )
        + f"\nVariant: {variant}\n"
        + (
            "\nKeyword routing predicts names only, with empty arguments and unchanged state.\n"
            if variant == "keyword-router"
            else ""
        )
        + failure_table(counts),
        encoding="utf-8",
    )
    estimates = result.estimates()

    def groups(named: dict[str, dict[Metric, Estimate]]) -> dict[str, Any]:
        return {
            name: {m: _estimate_json(e) for m, e in group.items()} for name, group in named.items()
        }

    aggregate = {
        "eval": EVAL_NAME,
        "variant": variant,
        "failure_categories": counts,
        "split": split,
        **({"dataset_sha256": dataset_sha256} if dataset_sha256 else {}),
        "date": run_date.isoformat(),
        **({"label": label} if label else {}),
        "model": model,
        "frozen_now": FROZEN_NOW.isoformat(),
        "k": result.k,
        "items": result.items,
        "cost_usd": cost,
        "tool_accuracy": estimates["correct_tool"].rate,
        "args_accuracy": estimates["correct_args"].rate,
        "exact_call_rate": estimates["exact_call"].rate,
        "harmful_rate": estimates["harmful"].rate,
        "outcome_rate": estimates["outcome"].rate if estimates["outcome"].items else None,
        "metrics": {m: _estimate_json(e) for m, e in estimates.items()},
        "by_tool": groups(_named(result.by_tool, NO_TOOL)),
        "by_source": groups(_named(result.by_source, UNTAGGED)),
        "per_item": result.per_item,  # each item's outcome in each run, for paired comparisons
    }
    (results_dir / f"{stem}.json").write_text(
        json.dumps(aggregate, indent=2) + "\n", encoding="utf-8"
    )
    (private_dir / f"{stem}.jsonl").write_text(
        "".join(json.dumps(dict(d, split=split, variant=variant)) + "\n" for d in details),
        encoding="utf-8",
    )


def cohort(items: list[dict[str, Any]], variant: str) -> list[dict[str, Any]]:
    field = {"no-history": "history", "no-pending": "pending_action"}.get(variant)
    return [item for item in items if item.get(field)] if field else items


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
    k: int = 1,
    variant: str = "production",
    cost: CostPolicy = COST_POLICY,
) -> RepeatedScore:
    """Rebuild and seed the eval database, run every item ``k`` times, score each run and write
    the results. ``label`` (e.g. "Baseline for #61") heads the summary and is kept in the
    aggregate. ``CostCapExceeded``, with nothing touched, when the estimated cost is over the
    cost policy's cap."""
    runs_per_item(k, test_set=False, report_k=REPORT_K)  # validates k
    check_eval_database(database_url)
    if variant in ABLATIONS and split != "dev":
        raise ValueError("Ablations require the Dev Set")
    items = cohort(load_split(dataset, split, load_dataset, lock), variant)
    for item in items:
        if variant == "no-history":
            del item["history"]
        elif variant == "no-pending":
            del item["pending_action"]
    digest = locked_digest(dataset, lock) if split == "test" else None
    if not items:
        raise ValueError(f"Empty {split} tool-call dataset")
    check_lookups(items)
    check_expected_states(items)  # the Test Set is not read through load_dataset
    settings = get_settings()
    if variant not in VARIANTS + ABLATIONS:
        raise ValueError(f"Unknown variant {variant}")
    offline = variant == "keyword-router"
    model = "none" if offline else HAIKU if variant == "haiku" else settings.llm_model
    if not offline:
        cost.check([PlannedRun(EVAL_NAME, len(items), k)], model=model)
    seeded = load_seed(seed)
    rebuild_database(database_url)

    cipher = TokenCipher(settings.token_encryption_key)
    responses = _Responses()
    llm = (
        None
        if offline
        else anthropic.AsyncAnthropic(
            api_key=settings.anthropic_api_key.get_secret_value().strip(),
            timeout=LLM_TIMEOUT_SECONDS,
            http_client=anthropic.DefaultAsyncHttpxClient(
                event_hooks={"response": [responses.hook]}
            ),
        )
    )
    engine = create_async_engine(database_url)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    item_runs = [_Run() for _ in range(k)]
    try:
        for repeat, run in enumerate(item_runs):
            for n, item in enumerate(items):
                await _run_item(
                    run,
                    item,
                    seed=merge_seed(seeded, item.get("seed")),
                    repeat=repeat,
                    wa_phone=f"1555{repeat:03d}{n:04d}",
                    sessions=sessions,
                    llm=llm,
                    model=model,
                    cipher=cipher,
                    responses=responses,
                    include_rules=variant != "no-rules",
                )
    finally:
        if llm is not None:
            await llm.close()
        await engine.dispose()
    spent = (
        0.0
        if offline
        else await owners_cost(
            database_url, [owner for run in item_runs for owner in run.owners], cost.prices
        )
    )

    result = RepeatedScore(
        [
            score(
                [
                    {
                        "id": item["id"],
                        "source": item.get("source"),
                        **run.expected[str(item["id"])],
                    }
                    for item in items
                ],
                run.predictions,
                end_states=run.end_states,
            )
            for run in item_runs
        ]
    )
    details = []
    for repeat, (run, run_score) in enumerate(zip(item_runs, result.runs, strict=True)):
        for item, item_score in zip(items, run_score.per_item, strict=True):
            prediction = run.predictions.get(item_score.id)
            details.append(
                {
                    "id": item_score.id,
                    "category": failure_category(
                        item_score, prediction, run.expected[item_score.id]
                    ),
                    "repeat": repeat,
                    "message": item["message"],
                    "scored_response": run.scored_at.get(item_score.id),
                    "expected": run.expected[item_score.id],
                    "predicted": None
                    if prediction is None
                    else [{"name": c.name, "args": c.args} for c in prediction.calls],
                    "correct_tool": item_score.correct_tool,
                    "correct_args": item_score.correct_args,
                    "exact_call": item_score.exact_call,
                    "harmful": item_score.harmful,
                    **(
                        {}
                        if item_score.outcome is None
                        else {
                            "outcome": item_score.outcome,
                            "expected_state": run.expected[item_score.id]["expected_state"],
                            "end_state": run.end_states.get(item_score.id),
                        }
                    ),
                    **run.outcomes[item_score.id],
                }
            )
    _write_results(
        result,
        details,
        split=split,
        variant=variant,
        dataset_sha256=digest,
        results_dir=results_dir,
        private_dir=private_dir,
        run_date=run_date,
        model=model,
        label=label,
        cost=spent,
    )
    return result


@dataclass
class _Run:
    """What one run of the dataset produced, by item id."""

    predictions: dict[str, Prediction] = field(default_factory=dict)
    expected: dict[str, dict[str, Any]] = field(default_factory=dict)  # references resolved
    scored_at: dict[str, int] = field(default_factory=dict)  # which response was scored, 1-based
    outcomes: dict[str, dict[str, Any]] = field(default_factory=dict)  # the reply or error
    end_states: dict[str, dict[str, Any]] = field(default_factory=dict)  # what the run stored
    owners: list[uuid.UUID] = field(default_factory=list)  # each item's fresh owner, to price


async def _run_item(
    run: _Run,
    item: dict[str, Any],
    *,
    seed: dict[str, Any],
    repeat: int,
    wa_phone: str,
    sessions: async_sessionmaker[AsyncSession],
    llm: anthropic.AsyncAnthropic | None,
    model: str,
    cipher: TokenCipher,
    responses: _Responses,
    include_rules: bool,
) -> None:
    """One item through the agent as a fresh owner, in run ``repeat`` (from 0), recorded in
    ``run``."""
    async with sessions() as session:
        user_id = await seed_owner(session, seed, wa_phone=wa_phone, cipher=cipher)
        run.owners.append(user_id)
        refs = await seeded_refs(session, user_id)
        item = resolve_refs(item, refs)
        inbound_id = await _store_item(session, user_id, item, repeat)
    item_id = str(item["id"])
    run.expected[item_id] = item["expected"]
    if "expected_state" in item:
        run.expected[item_id] = {**item["expected"], "expected_state": item["expected_state"]}
    calendar = FakeCalendar(
        seed.get("calendar_events", []), time_zone=seed.get("timezone", "America/Chicago")
    )
    if llm is None:
        run.predictions[item_id] = _route(item["message"])
        run.outcomes[item_id] = {"reply": None, "error": None}
        if "expected_state" in item:
            async with sessions() as session:
                run.end_states[item_id] = await read_end_state(session, user_id, calendar)
        return
    responses.bodies.clear()
    reply: str | None = None
    failure: str | None = None
    async with httpx.AsyncClient(transport=calendar.transport()) as http:
        try:
            reply = await agent_reply(
                sessions=sessions,
                http=http,
                llm=llm,
                model_override=model,
                include_rules=include_rules,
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
        run.scored_at[item_id], calls = found
        run.predictions[item_id] = Prediction(calls)
    async with sessions() as session:
        run_error = (
            await session.execute(
                select(AgentRun.error).where(
                    AgentRun.message_id == inbound_id,
                    AgentRun.kind == AgentRunKind.AGENT,  # not a Syllabus's ingestion
                )
            )
        ).scalar_one_or_none()
        if "expected_state" in item:
            run.end_states[item_id] = await read_end_state(session, user_id, calendar)
    run.outcomes[item_id] = {"reply": reply, "error": failure or run_error}


def _route(message: str) -> Prediction:
    """First matching intent wins. Predict a name only, leaving the seeded state unchanged."""
    for pattern, tool in (
        (r"confirm|yes", "confirm_action"),
        (r"cancel|no", "cancel_action"),
        (r"grade|score|scored|got", "record_grade"),
        (r"grading|weights?", "get_grading_scheme"),
        (r"syllabus|policy", "search_syllabus"),
        (r"add.*(?:deadline|due)", "add_deadline"),
        (r"deadlines?|due|exams?|assignments?|homework|quizzes|quiz", "get_deadlines"),
        (r"move|reschedule", "update_event"),
        (r"book|add|create|schedule a", "create_event"),
        (r"calendar|events?|schedule|today|tomorrow", "list_events"),
    ):
        if re.search(rf"\b(?:{pattern})\b", message, re.I):
            return Prediction([ToolCall(tool, {})])
    return Prediction()
