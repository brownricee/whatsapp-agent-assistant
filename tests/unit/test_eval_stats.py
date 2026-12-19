"""Interval estimates for eval scores (#85): Wilson intervals, pass^k and the bootstrap, against
hand-computed and fixed-seed values."""

from collections.abc import Sequence

import pytest

from evals.stats import Interval, bootstrap, pass_k, wilson


@pytest.mark.parametrize(
    ("rate", "n", "low", "high"),
    [
        # Hand-computed: centre (p + z²/2n) / (1 + z²/n), half-width
        # z·sqrt(p(1-p)/n + z²/4n²) / (1 + z²/n), z = 1.96.
        (0.8, 10, 0.4902, 0.9433),
        (0.5, 100, 0.4038, 0.5962),
        (0.0, 10, 0.0, 0.2775),
        (1.0, 10, 0.7225, 1.0),
        (1.0, 2, 0.3424, 1.0),
        # A rate averaged over repeats: 4.4 passes of 5 items
        (0.88, 5, 0.4444, 0.9853),
    ],
)
def test_wilson_intervals(rate: float, n: int, low: float, high: float) -> None:
    interval = wilson(rate, n)
    assert interval.low == pytest.approx(low, abs=1e-4)
    assert interval.high == pytest.approx(high, abs=1e-4)


def test_wilson_with_no_units_knows_nothing() -> None:
    assert wilson(0.0, 0) == Interval(0.0, 1.0)


def test_pass_k_counts_units_passing_every_run() -> None:
    runs = [[True, True, True], [True, False, True], [False, False, False], [True, True, True]]
    assert pass_k(runs) == 0.5
    assert pass_k([[True]]) == 1.0
    assert pass_k([]) == 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def test_the_bootstrap_is_fixed_by_its_seed() -> None:
    units = [0.12, 0.35, 0.41, 0.58, 0.66, 0.73, 0.9, 0.97]
    interval = bootstrap(units, mean, seed=7, resamples=2000)
    assert interval == bootstrap(units, mean, seed=7, resamples=2000)
    assert interval != bootstrap(units, mean, seed=8, resamples=2000)
    assert interval is not None
    # Fixed-seed values: Python's Mersenne Twister is stable across versions for choices().
    assert interval.low == pytest.approx(0.405, abs=1e-9)
    assert interval.high == pytest.approx(0.76625, abs=1e-9)
    assert 0.405 < mean(units) < 0.76625


def test_the_bootstrap_of_identical_units_has_no_width() -> None:
    assert bootstrap([0.5, 0.5, 0.5], mean, resamples=100) == Interval(0.5, 0.5)


def test_undefined_resamples_are_dropped() -> None:
    def first_nonzero(values: Sequence[int]) -> float | None:
        nonzero = [v for v in values if v]
        return mean([float(v) for v in nonzero]) if nonzero else None

    interval = bootstrap([0, 1], first_nonzero, resamples=200)
    assert interval == Interval(1.0, 1.0)
    assert bootstrap([0, 0], first_nonzero, resamples=50) is None
    assert bootstrap([], first_nonzero) is None
