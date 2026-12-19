"""The latency and cost scorer (#76).

Median and p95 latency, tokens per message and dollars per message, agent and ingestion runs
apart, from ``agent_runs`` rows. A message's numbers are the sum of its rows (an ingestion is
several LLM calls). Dollars use a per-model price table: uncached input, cache read, cache write
and output, per million tokens. Expected numbers are worked by hand.
"""

import uuid

import pytest

from evals.latency_cost.scoring import Price, Run, median, p95, run_cost, score

PRICE = Price(input=2.00, cache_read=0.10, cache_write=2.50, output=10.00)
PRICES = {"m": PRICE}


def run(
    *,
    kind: str = "agent",
    message: uuid.UUID | None = None,
    model: str = "m",
    input_tokens: int = 0,
    cache_read: int = 0,
    cache_write: int = 0,
    output_tokens: int = 0,
    latency_ms: int = 0,
) -> Run:
    return Run(
        message_id=message or uuid.uuid4(),
        kind=kind,
        model=model,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
    )


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([5.0], 5.0),
        ([3.0, 1.0, 2.0], 2.0),
        # an even count: the mean of the middle two
        ([4.0, 1.0, 3.0, 2.0], 2.5),
        ([10.0, 10.0, 30.0, 40.0], 20.0),
    ],
)
def test_median(values: list[float], expected: float) -> None:
    assert median(values) == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([7.0], 7.0),
        # nearest rank: the ceil(0.95 n)-th smallest value
        ([1.0, 2.0], 2.0),  # rank 2
        ([float(v) for v in range(1, 21)], 19.0),  # n=20: rank 19
        ([float(v) for v in range(1, 101)], 95.0),  # n=100: rank 95
        ([float(v) for v in range(101, 0, -1)], 96.0),  # n=101, unsorted: rank 96
    ],
)
def test_p95_is_nearest_rank(values: list[float], expected: float) -> None:
    assert p95(values) == expected


def test_median_and_p95_of_nothing_are_none() -> None:
    assert median([]) is None
    assert p95([]) is None


@pytest.mark.parametrize(
    ("r", "dollars"),
    [
        # 1M uncached input: $2
        (run(input_tokens=1_000_000), 2.00),
        # 1M output: $10
        (run(output_tokens=1_000_000), 10.00),
        # input_tokens is the total read; the cached share is priced apart:
        # 1M total = 200k uncached ($0.40) + 500k cache read ($0.05) + 300k cache write ($0.75)
        (run(input_tokens=1_000_000, cache_read=500_000, cache_write=300_000), 1.20),
        # a typical agent call: 12,000 read from cache, 1,500 new, 400 out
        # 1,500 x 2 + 12,000 x 0.10 + 400 x 10 = 3,000 + 1,200 + 4,000 = 8,200 per million
        (run(input_tokens=13_500, cache_read=12_000, output_tokens=400), 0.0082),
    ],
)
def test_run_cost_prices_each_token_kind(r: Run, dollars: float) -> None:
    assert run_cost(r, PRICES) == pytest.approx(dollars)


def test_a_model_with_no_price_is_an_error() -> None:
    with pytest.raises(KeyError, match="claude-unknown"):
        run_cost(run(model="claude-unknown", input_tokens=1), PRICES)


def test_agent_and_ingestion_runs_are_reported_apart() -> None:
    rows = [
        run(kind="agent", input_tokens=1000, output_tokens=100, latency_ms=2000),
        run(kind="agent", input_tokens=3000, output_tokens=300, latency_ms=4000),
        run(kind="ingestion", input_tokens=50_000, output_tokens=2000, latency_ms=30_000),
    ]
    result = score(rows, PRICES)
    assert result.agent.messages == 2
    assert result.agent.latency_ms.median == 3000
    assert result.agent.tokens.median == 2200  # (1100 + 3300) / 2
    assert result.ingestion.messages == 1
    assert result.ingestion.latency_ms.median == 30_000
    assert result.ingestion.tokens.median == 52_000


def test_a_messages_runs_are_summed() -> None:
    """An ingestion is detection then extraction, two rows for one message: one message's
    latency, tokens and dollars are their sums."""
    syllabus = uuid.uuid4()
    rows = [
        run(
            kind="ingestion",
            message=syllabus,
            input_tokens=4000,
            output_tokens=100,
            latency_ms=1500,
        ),
        run(
            kind="ingestion",
            message=syllabus,
            input_tokens=20_000,
            output_tokens=3000,
            latency_ms=25_000,
        ),
    ]
    result = score(rows, PRICES).ingestion
    assert result.messages == 1
    assert result.latency_ms.median == 26_500
    assert result.tokens.median == 27_100
    # 24,000 x 2 + 3,100 x 10 = 48,000 + 31,000 = 79,000 per million
    assert result.dollars.median == pytest.approx(0.079)
    assert result.total_dollars == pytest.approx(0.079)


def test_dollars_per_message_has_median_p95_and_mean() -> None:
    # Four agent messages costing $0.001, $0.002, $0.003 and $0.010 (output tokens at $10/M).
    rows = [run(output_tokens=n) for n in (100, 200, 300, 1000)]
    dollars = score(rows, PRICES).agent.dollars
    assert dollars.median == pytest.approx(0.0025)
    assert dollars.p95 == pytest.approx(0.010)
    assert dollars.mean == pytest.approx(0.004)


def test_a_kind_with_no_runs_has_no_numbers() -> None:
    result = score([run(kind="agent", output_tokens=1, latency_ms=10)], PRICES)
    assert result.ingestion.messages == 0
    assert result.ingestion.latency_ms.median is None
    assert result.ingestion.dollars.mean is None
    assert result.ingestion.total_dollars == 0.0


def test_the_default_model_has_a_price() -> None:
    """A run on ``LLM_MODEL``'s default never stops the eval for want of a price."""
    from app.core.config import Settings
    from evals.config import PRICES as CONFIGURED

    assert Settings.model_fields["llm_model"].default in CONFIGURED
