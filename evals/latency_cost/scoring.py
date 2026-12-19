"""The latency and cost scorer: ``agent_runs`` rows and prices in, metrics out. Pure: no
database, no API.

Rows are grouped by message, agent and ingestion runs apart. An agent message has one row; a
Syllabus's ingestion has one row per LLM call (course detection, then extraction), run one after
the other, so a message's latency, tokens and dollars are the sums of its rows. Tokens are every
input token the model read (cached or not, as ``agent_runs.input_tokens`` stores them) plus
output tokens.

Dollars per row: uncached input (``input_tokens - cache_read - cache_write``), cache read, cache
write and output tokens, each at its own price per million tokens for the row's model. A model
missing from the price table is a ``KeyError``, never a silent $0.

Median is the middle value, or the mean of the middle two. p95 is the nearest rank: the
``ceil(0.95 n)``-th smallest value, always a value that was observed. Both are None with no
messages.
"""

import math
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from app.db.models import AgentRunKind

TOKENS_PER_PRICE = 1_000_000  # prices are per million tokens


@dataclass(frozen=True)
class Price:
    """USD per million tokens."""

    input: float  # uncached input
    cache_read: float
    cache_write: float  # 5-minute cache write
    output: float


@dataclass(frozen=True)
class Run:
    """One ``agent_runs`` row: the fields latency and cost need."""

    message_id: uuid.UUID
    kind: str  # an AgentRunKind value
    model: str
    input_tokens: int  # every input token read, cached or not
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int
    latency_ms: int


@dataclass(frozen=True)
class Spread:
    median: float | None
    p95: float | None
    mean: float | None


@dataclass(frozen=True)
class KindStats:
    """Per-message numbers for one kind of run."""

    messages: int
    latency_ms: Spread
    tokens: Spread
    dollars: Spread
    total_dollars: float
    models: list[str]  # the models the rows name, sorted


@dataclass(frozen=True)
class LatencyCost:
    agent: KindStats
    ingestion: KindStats


def median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def p95(values: Sequence[float]) -> float | None:
    """The nearest-rank 95th percentile."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def check_priced(model: str, prices: Mapping[str, Price]) -> None:
    """``KeyError`` when ``model`` has no price: a run with it could not be priced."""
    if model not in prices:
        raise KeyError(f"no price for model {model!r}: add it to evals/config.py")


def run_cost(run: Run, prices: Mapping[str, Price]) -> float:
    """The row's dollars. ``KeyError`` when its model has no price."""
    check_priced(run.model, prices)
    price = prices[run.model]
    uncached = run.input_tokens - run.cache_read_tokens - run.cache_write_tokens
    return (
        uncached * price.input
        + run.cache_read_tokens * price.cache_read
        + run.cache_write_tokens * price.cache_write
        + run.output_tokens * price.output
    ) / TOKENS_PER_PRICE


def _spread(values: Sequence[float]) -> Spread:
    return Spread(
        median=median(values),
        p95=p95(values),
        mean=sum(values) / len(values) if values else None,
    )


def _kind_stats(runs: Iterable[Run], prices: Mapping[str, Price]) -> KindStats:
    latency: dict[uuid.UUID, float] = {}
    tokens: dict[uuid.UUID, float] = {}
    dollars: dict[uuid.UUID, float] = {}
    models: set[str] = set()
    for r in runs:
        latency[r.message_id] = latency.get(r.message_id, 0) + r.latency_ms
        tokens[r.message_id] = tokens.get(r.message_id, 0) + r.input_tokens + r.output_tokens
        dollars[r.message_id] = dollars.get(r.message_id, 0.0) + run_cost(r, prices)
        models.add(r.model)
    return KindStats(
        messages=len(latency),
        latency_ms=_spread(list(latency.values())),
        tokens=_spread(list(tokens.values())),
        dollars=_spread(list(dollars.values())),
        total_dollars=sum(dollars.values()),
        models=sorted(models),
    )


def score(runs: Sequence[Run], prices: Mapping[str, Price]) -> LatencyCost:
    return LatencyCost(
        agent=_kind_stats((r for r in runs if r.kind == AgentRunKind.AGENT), prices),
        ingestion=_kind_stats((r for r in runs if r.kind == AgentRunKind.INGESTION), prices),
    )
