"""The cost policy every paid eval run is checked against before it starts.

A run's estimated dollars are its items x k x variants x the eval's estimated dollars per item
run, summed over the evals it covers. Above the cap it refuses with ``CostCapExceeded``, and a
model with no price refuses with ``KeyError``: either way before the database or the API is
touched. The tool-call and extraction runners check their own run; ``evals.report_preflight``
checks the whole ``make evals-report`` (both evals at the report k) before either starts, so the
combined estimate must fit the cap.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from evals.config import COST_CAP_USD, ESTIMATED_USD_PER_ITEM, HAIKU_FACTOR, PRICES
from evals.latency_cost.scoring import Price, check_priced


class CostCapExceeded(ValueError):
    """A run's estimated cost is over the cap: it refused to start."""


@dataclass(frozen=True)
class PlannedRun:
    """One eval's share of a run: ``eval_name`` (a runner's ``EVAL_NAME``) over ``items`` items
    (or syllabi), each run ``k`` times per variant."""

    eval_name: str
    items: int
    k: int
    variants: int = 1
    variant: str = "production"


@dataclass(frozen=True)
class CostPolicy:
    """The cap, the price table a run is priced with, and each eval's estimated dollars per item
    run (by ``EVAL_NAME``)."""

    cap_usd: float = COST_CAP_USD
    prices: Mapping[str, Price] = field(default_factory=lambda: PRICES)
    estimated_usd_per_item: Mapping[str, float] = field(
        default_factory=lambda: ESTIMATED_USD_PER_ITEM
    )

    def estimate(self, runs: Sequence[PlannedRun]) -> float:
        """The planned runs' estimated dollars."""
        return round(sum(self._dollars(run) for run in runs), 12)

    def check(self, runs: Sequence[PlannedRun], *, model: str) -> float:
        """The planned runs' estimated dollars. ``KeyError`` when ``model`` has no price;
        ``CostCapExceeded`` above the cap. Check before touching the database or the API."""
        check_priced(model, self.prices)
        estimate = self.estimate(runs)
        if estimate > self.cap_usd:
            parts = "; ".join(
                f"{run.eval_name}: {run.items} items x k={run.k} x {run.variants} variant(s) x "
                f"${self._rate(run):g} an item run"
                for run in runs
            )
            raise CostCapExceeded(
                f"estimated ${estimate:.2f} ({parts}) is over the ${self.cap_usd:.2f} cost cap "
                "in evals/config.py"
            )
        return estimate

    def _rate(self, run: PlannedRun) -> float:
        rate = self.estimated_usd_per_item[run.eval_name]
        return rate * HAIKU_FACTOR if run.variant == "haiku" else rate

    def _dollars(self, run: PlannedRun) -> float:
        return run.items * run.k * run.variants * self._rate(run)


COST_POLICY = CostPolicy()
