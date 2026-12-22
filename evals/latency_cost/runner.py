"""The latency and cost runner: the eval database's ``agent_runs`` rows, priced and written.

No API calls. It reads what the other evals left in the eval database: the tool-call eval's agent
runs (one per dataset item) and the extraction evals' ingestion runs (detection and extraction,
per syllabus), told apart by their owner's phone number (``EXTRACTION_OWNER``). The tool-call
eval's own ingestion runs (an item answering the Course question ingests its waiting Syllabus, an
invented three-line one) are left out, so the ingestion column measures real syllabi only. The
Q&A eval's agent runs (its owners' numbers start ``QA_OWNER``) are left out too.
``make evals`` runs it last, after the tool-call eval rebuilt the database, so the rows are that
run's and no other. Run on its own, it reads whatever the database holds, including the rows of
an extraction eval run again by hand. After ``make evals-report``, name the production model
(``model``): that database also holds the Haiku baseline's ingestions.

Writes ``latency_cost-<date>.md`` (the summary table) and ``.json`` (aggregate) to the committed
results folder. There is no per-item detail: the rows hold no syllabus text worth keeping apart.
"""

import json
import uuid
from collections.abc import Callable, Collection, Mapping
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import ColumnElement, and_, or_, select, true
from sqlalchemy.ext.asyncio import create_async_engine

from app.db.models import AgentRun, AgentRunKind, User
from evals.harness import EXTRACTION_OWNER, QA_OWNER, check_eval_database
from evals.latency_cost.scoring import KindStats, LatencyCost, Price, Run, run_cost, score

EVAL_NAME = "latency_cost"
NO_VALUE = "–"  # a cell with no number: no runs of that kind


async def load_runs(database_url: str, model: str | None = None) -> list[Run]:
    """Every agent run, and the extraction evals' ingestion runs. Only ``model``'s when named:
    a report leaves its Haiku baseline's ingestions beside production's in the one database."""
    only_model = AgentRun.model == model if model else true()
    return await _load_runs(
        database_url,
        only_model
        & or_(
            and_(
                AgentRun.kind == AgentRunKind.AGENT,
                ~User.wa_phone.startswith(QA_OWNER, autoescape=True),
            ),
            User.wa_phone.startswith(EXTRACTION_OWNER, autoescape=True),
        ),
    )


async def owners_cost(
    database_url: str, owners: Collection[uuid.UUID], prices: Mapping[str, Price]
) -> float:
    """The dollars of every run, agent and ingestion, of ``owners``: what one eval run spent, as
    each eval run seeds owners of its own. ``KeyError`` when a run's model has no price."""
    if not owners:
        return 0.0
    rows = await _load_runs(database_url, AgentRun.user_id.in_(owners))
    return sum(run_cost(r, prices) for r in rows)


def cost_line(dollars: float) -> str:
    """The summary's line stating what the run cost."""
    return (
        f"Cost: {_dollars(dollars)}, from this run's `agent_runs` rows at the prices in "
        "`evals/config.py`.\n"
    )


async def _load_runs(database_url: str, where: ColumnElement[bool]) -> list[Run]:
    engine = create_async_engine(database_url)
    try:
        async with engine.connect() as conn:
            rows = await conn.execute(
                select(
                    AgentRun.message_id,
                    AgentRun.kind,
                    AgentRun.model,
                    AgentRun.input_tokens,
                    AgentRun.cache_read_tokens,
                    AgentRun.cache_write_tokens,
                    AgentRun.output_tokens,
                    AgentRun.latency_ms,
                )
                .join(User, User.id == AgentRun.user_id)
                .where(where)
            )
            return [Run(*row) for row in rows.all()]
    finally:
        await engine.dispose()


def _seconds(ms: float | None) -> str:
    return NO_VALUE if ms is None else f"{ms / 1000:.1f} s"


def _tokens(n: float | None) -> str:
    return NO_VALUE if n is None else f"{n:,.0f}"


def _dollars(d: float | None) -> str:
    return NO_VALUE if d is None else f"${d:.4f}"


def _prices_used(result: LatencyCost, prices: Mapping[str, Price]) -> dict[str, Price]:
    """The prices of the models the runs name, by model."""
    models = set(result.agent.models) | set(result.ingestion.models)
    return {m: p for m, p in sorted(prices.items()) if m in models}


def _summary_markdown(
    result: LatencyCost, *, run_date: date, prices: Mapping[str, Price], model: str | None
) -> str:
    agent, ingestion = result.agent, result.ingestion

    def row(
        name: str, cell: Callable[[float | None], str], pick: Callable[[KindStats], float | None]
    ) -> str:
        return f"| {name} | {cell(pick(agent))} | {cell(pick(ingestion))} |\n"

    priced = "".join(
        f"| `{m}` | ${p.input:g} | ${p.cache_read:g} | ${p.cache_write:g} | ${p.output:g} |\n"
        for m, p in _prices_used(result, prices).items()
    )
    return (
        f"# Latency and cost, {run_date.isoformat()}\n"
        "\n"
        "From the `agent_runs` rows of this run's evals: agent runs from the tool-call eval, "
        "ingestion runs from the extraction evals. Per message: an agent message is one run; "
        "a Syllabus's ingestion is its LLM calls (detection, then extraction) summed. Tokens "
        "are every input token read, cached or not, plus output. p95 is the nearest rank."
        + (f" Only runs of `{model}`." if model else "")
        + "\n\n"
        "| Metric | Agent | Ingestion |\n"
        "|---|---|---|\n"
        + row("Messages", lambda n: str(int(n or 0)), lambda k: k.messages)
        + row("Latency median", _seconds, lambda k: k.latency_ms.median)
        + row("Latency p95", _seconds, lambda k: k.latency_ms.p95)
        + row("Tokens per message, median", _tokens, lambda k: k.tokens.median)
        + row("Tokens per message, p95", _tokens, lambda k: k.tokens.p95)
        + row("Dollars per message, median", _dollars, lambda k: k.dollars.median)
        + row("Dollars per message, p95", _dollars, lambda k: k.dollars.p95)
        + row("Dollars per message, mean", _dollars, lambda k: k.dollars.mean)
        + row("Dollars, total", _dollars, lambda k: k.total_dollars if k.messages else None)
        + "\n"
        "## Prices\n"
        "\n"
        "USD per million tokens, from `evals/config.py`.\n"
        "\n"
        "| Model | Input | Cache read | Cache write | Output |\n"
        "|---|---|---|---|---|\n"
        f"{priced}"
    )


def _kind_aggregate(stats: KindStats) -> dict[str, Any]:
    return {
        "messages": stats.messages,
        "models": stats.models,
        "latency_ms": asdict(stats.latency_ms),
        "tokens": asdict(stats.tokens),
        "dollars": {**asdict(stats.dollars), "total": stats.total_dollars},
    }


def _write_results(
    result: LatencyCost,
    *,
    results_dir: Path,
    run_date: date,
    prices: Mapping[str, Price],
    model: str | None,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{EVAL_NAME}-{run_date.isoformat()}"
    (results_dir / f"{stem}.md").write_text(
        _summary_markdown(result, run_date=run_date, prices=prices, model=model), encoding="utf-8"
    )
    aggregate = {
        "eval": EVAL_NAME,
        "date": run_date.isoformat(),
        "agent": _kind_aggregate(result.agent),
        "ingestion": _kind_aggregate(result.ingestion),
        "prices": {m: asdict(p) for m, p in _prices_used(result, prices).items()},
    }
    (results_dir / f"{stem}.json").write_text(
        json.dumps(aggregate, indent=2) + "\n", encoding="utf-8"
    )


async def run_latency_cost_eval(
    *,
    database_url: str,
    results_dir: Path,
    run_date: date,
    prices: Mapping[str, Price],
    model: str | None = None,
) -> LatencyCost:
    """Price every run in the eval database (only ``model``'s when named) and write the summary
    and aggregate. ``KeyError``, before anything is written, when a run's model has no price."""
    check_eval_database(database_url)
    result = score(await load_runs(database_url, model), prices)
    _write_results(result, results_dir=results_dir, run_date=run_date, prices=prices, model=model)
    return result
