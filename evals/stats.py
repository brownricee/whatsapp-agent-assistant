"""Interval estimates for eval scores. Pure: no database, no API.

- ``wilson``: the Wilson score 95% interval for a rate. The tool-call eval gives it the number of
  items as ``n``, not items x repeats, because the repeats of one item are not independent (an
  item the model gets wrong it tends to get wrong every time). A rate averaged over repeats is a
  fraction of a success per item, which the Wilson formula takes as it is.
- ``pass_k``: the share of items that pass in every one of their runs.
- ``bootstrap``: a percentile 95% interval from resampling units with replacement. The extraction
  eval resamples syllabi, not Deadlines, so the interval reflects how much syllabi differ. The
  seed and resample count are fixed (``BOOTSTRAP_SEED``, ``RESAMPLES``) and recorded in every
  result, so the same results always give the same interval.
"""

import math
import random
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass

Z_95 = 1.959963984540054  # the standard normal's 97.5th percentile
BOOTSTRAP_SEED = 80  # #80, the eval-rigor spec: fixed so intervals are reproducible
RESAMPLES = 10_000


@dataclass(frozen=True)
class Interval:
    low: float
    high: float


def wilson(rate: float, n: int, z: float = Z_95) -> Interval:
    """The Wilson score interval for ``rate`` observed over ``n`` independent units; (0, 1),
    knowing nothing, when there are none."""
    if n <= 0:
        return Interval(0.0, 1.0)
    z2 = z * z
    centre = (rate + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(rate * (1 - rate) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return Interval(max(0.0, centre - half), min(1.0, centre + half))


def pass_k(runs: Sequence[Sequence[bool]]) -> float:
    """The share of units (each a sequence of its runs' outcomes) that pass in every run."""
    return sum(all(unit) for unit in runs) / len(runs) if runs else 0.0


def bootstrap[T](
    units: Sequence[T],
    statistic: Callable[[Sequence[T]], float | None],
    *,
    seed: int = BOOTSTRAP_SEED,
    resamples: int = RESAMPLES,
) -> Interval | None:
    """The 2.5th and 97.5th percentiles of ``statistic`` over ``resamples`` resamples of
    ``units`` with replacement. A resample where the statistic is undefined (None) is dropped;
    None when there are no units or no resample is defined."""
    if not units:
        return None
    rng = random.Random(seed)  # noqa: S311 - reproducible resampling, not secrecy
    values = [
        value
        for _ in range(resamples)
        if (value := statistic(rng.choices(units, k=len(units)))) is not None
    ]
    if not values:
        return None
    if len(values) == 1:
        return Interval(values[0], values[0])
    cuts = statistics.quantiles(values, n=40, method="inclusive")  # every 2.5%
    return Interval(cuts[0], cuts[-1])
