"""Eval configuration: the per-model price table runs are priced with, the cost cap and each
eval's estimated dollars per item run (applied by ``evals.cost``).

USD per million tokens, Anthropic first-party API rates (claude-api skill's model table, cached
2026-11-03). Cache write is the 5-minute cache's (1.25x input), the only one the app uses.
Claude Haiku 5.5's price is its rate for prompts up to 100K tokens, which every agent and
ingestion call is. A run whose model is missing here stops the latency and cost eval with a
``KeyError``: add the model rather than let it count as free.
"""

from evals.latency_cost.scoring import Price

HAIKU = "claude-haiku-5-5"

PRICES: dict[str, Price] = {
    "claude-sonnet-5-5": Price(input=2.00, cache_read=0.10, cache_write=2.50, output=10.00),
    "claude-opus-5-5": Price(input=4.00, cache_read=0.20, cache_write=5.00, output=20.00),
    HAIKU: Price(input=0.10, cache_read=0.01, cache_write=0.125, output=0.50),
    "claude-fable-5-2": Price(input=8.00, cache_read=0.20, cache_write=10.00, output=40.00),
}

# The cost cap: a run whose estimated cost (items x k x variants x the eval's dollars per item
# run, below) is over it refuses to start, touching neither the database nor the API. It applies
# to each runner's own run and to the whole ``make evals-report`` together. At 150 items and ten
# syllabi, production estimates to $10.50 and Haiku to $1.05. Actual usage varies.
# Haiku costs 5% of Sonnet per input, write and output token and 10% per cache
# read. Use the largest ratio for every token against the rounded-up Sonnet p95.
HAIKU_FACTOR = 0.10
COST_CAP_USD = 20.00

# Dollars per item run, by eval (each runner's ``EVAL_NAME``), rounded up from the 2026-12-19
# latency and cost table's p95 per message (agent $0.0114, ingestion $0.0485) so an estimate
# errs high.
ESTIMATED_USD_PER_ITEM: dict[str, float] = {
    "tool_calls": 0.012,  # one agent message
    "extraction": 0.05,  # one syllabus's ingestion: detection, then extraction
}
