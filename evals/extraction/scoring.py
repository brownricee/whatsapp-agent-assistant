"""The extraction scorers: labels and predictions in, metrics out. Pure: no database, no API.

Deadlines, per course: a predicted Deadline matches a labelled one when the type is the same, the
day is within ``DAY_TOLERANCE`` and the titles fuzzy-match (``titles_match``). Matching is one to
one: the most matches, and of those the most on the same day. The counts are summed
over every course: precision is matches over predicted Deadlines, recall matches over labelled
ones, and date-exact the share of matches on the very same day.

Titles fuzzy-match when they carry the same numbers ("Homework 3" is never "Homework 4", nor
"Exam 1" plain "Exam") and their words, short forms spelled out as ingestion spells them ("HW"
is "homework"), are the same, one title's words all appear in the other ("Midterm" and "Midterm
Exam"), or they are nearly the same (a typo). Case and punctuation never matter.

Grading, per course: right when the extracted Grading Components pair up one to one with the
labelled ones, names fuzzy-matching as titles do and weights equal. A missing or extra
component, or any weight off, makes the course wrong. A course whose syllabus states no scheme
is labelled with none, and is right when none is extracted. The metric is the share of courses
right.

Repeats and intervals: with k runs, each syllabus's counts are summed over its runs
(``per_syllabus_over_runs``). Precision, recall and date-exact are then reported two ways:
pooled over every Deadline (``pooled``: one large syllabus weighs the most) and averaged per
syllabus (``per_syllabus_mean``: each syllabus weighs the same; a syllabus where the metric is
undefined, e.g. precision when nothing was predicted, is left out of the mean). Each has a 95%
interval bootstrapped over syllabi, not Deadlines (``estimate_deadlines``; see ``evals.stats``).
The grading share is each syllabus's share of runs right, averaged, also bootstrapped over
syllabi.
"""

import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from difflib import SequenceMatcher
from typing import Literal

from app.ingestion.deadlines import TITLE_WORDS
from evals.stats import BOOTSTRAP_SEED, RESAMPLES, Interval, bootstrap

DAY_TOLERANCE = 1  # days either way
SIMILAR_TITLE_FROM = 0.7  # word similarity from which two titles fuzzy-match
WEIGHT_TOLERANCE = 1e-6  # floating-point noise, not a different weight


@dataclass(frozen=True)
class DeadlineItem:
    """A Deadline as labelled or extracted: its title, type and due day (in the User Timezone;
    None for one extracted with no date, which matches nothing)."""

    title: str
    type: str
    day: date | None


@dataclass(frozen=True)
class Weight:
    """A Grading Component as labelled or extracted: its name and weight (0.3 is 30%)."""

    name: str
    weight: float


@dataclass(frozen=True)
class DeadlineScore:
    labelled: int
    predicted: int
    matched: int
    exact: int  # matches on the same day
    per_course: Mapping[str, "DeadlineScore"] = field(default_factory=dict)

    @property
    def precision(self) -> float:
        return self.matched / self.predicted if self.predicted else 0.0

    @property
    def recall(self) -> float:
        return self.matched / self.labelled if self.labelled else 0.0

    @property
    def date_exact(self) -> float:
        return self.exact / self.matched if self.matched else 0.0


def _title_parts(title: str) -> tuple[list[str], list[int]]:
    tokens = re.findall(r"[a-z]+|\d+", title.lower())
    words = [TITLE_WORDS.get(t, t) for t in tokens if not t.isdigit()]
    return words, [int(t) for t in tokens if t.isdigit()]


def titles_match(a: str, b: str) -> bool:
    """Whether two titles name the same Deadline (or Grading Component), fuzzily."""
    a_words, a_numbers = _title_parts(a)
    b_words, b_numbers = _title_parts(b)
    if a_numbers != b_numbers:
        return False
    a_set, b_set = set(a_words), set(b_words)
    if a_set and b_set and (a_set <= b_set or b_set <= a_set):
        return True
    ratio = SequenceMatcher(None, " ".join(a_words), " ".join(b_words)).ratio()
    return ratio >= SIMILAR_TITLE_FROM


def best_matching(pairs: Mapping[tuple[int, int], int]) -> dict[int, int]:
    """A one-to-one matching with the most pairs, and of those the least total cost, as
    predicted index -> labelled index. ``pairs`` maps each (labelled, predicted) pair that may
    match to its cost.

    Successive shortest augmenting paths (Bellman-Ford, as a path can undo a pair at minus its
    cost): each augmentation adds one pair at the least extra cost, so the matching stays the
    cheapest of its size until no path is left."""
    paired: dict[int, int] = {}  # predicted -> labelled
    while True:
        taken = set(paired.values())
        # Nodes are ("l", labelled) or ("p", predicted); paths start at a free labelled item.
        dist: dict[tuple[str, int], int] = {("l", e): 0 for e, _ in pairs if e not in taken}
        came_from: dict[tuple[str, int], tuple[str, int]] = {}
        for _ in range(2 * len(pairs) + 2):
            changed = False
            for (e, p), cost in pairs.items():
                if paired.get(p) == e:  # matched: the path may undo it, from p back to e
                    head, tail, step = ("p", p), ("l", e), -cost
                else:
                    head, tail, step = ("l", e), ("p", p), cost
                if head in dist and dist[head] + step < dist.get(tail, sys.maxsize):
                    dist[tail], came_from[tail] = dist[head] + step, head
                    changed = True
            if not changed:
                break
        free = [n for n in dist if n[0] == "p" and n[1] not in paired]
        if not free:
            return paired
        node = min(free, key=lambda n: dist[n])
        while node in came_from:
            previous = came_from[node]
            if node[0] == "p":
                paired[node[1]] = previous[1]
            node = previous


def _deadline_counts(
    labelled: Sequence[DeadlineItem], predicted: Sequence[DeadlineItem]
) -> tuple[int, int]:
    """The matches and same-day matches between one course's labels and predictions: the most
    matches, and of those the most on the same day (a pair costs its days apart)."""
    pairs = {
        (e, n): abs((p.day - label.day).days)
        for e, label in enumerate(labelled)
        for n, p in enumerate(predicted)
        if p.day is not None
        and label.day is not None
        and p.type == label.type
        and abs((p.day - label.day).days) <= DAY_TOLERANCE
        and titles_match(p.title, label.title)
    }
    paired = best_matching(pairs)
    exact = sum(predicted[p].day == labelled[e].day for p, e in paired.items())
    return len(paired), exact


def score_deadlines(
    labels: Mapping[str, Sequence[DeadlineItem]],
    predictions: Mapping[str, Sequence[DeadlineItem]],
) -> DeadlineScore:
    """Score every labelled course, summed, with each course's own counts in ``per_course``.
    A course with no prediction (its run failed) predicted nothing."""
    per_course: dict[str, DeadlineScore] = {}
    for course, labelled in labels.items():
        found = predictions.get(course, [])
        matched, exact = _deadline_counts(labelled, found)
        per_course[course] = DeadlineScore(len(labelled), len(found), matched, exact)
    scores = per_course.values()
    return DeadlineScore(
        labelled=sum(s.labelled for s in scores),
        predicted=sum(s.predicted for s in scores),
        matched=sum(s.matched for s in scores),
        exact=sum(s.exact for s in scores),
        per_course=per_course,
    )


@dataclass(frozen=True)
class GradingScore:
    courses: int
    all_correct: int  # courses whose extracted weights all equal the labels
    per_course: Mapping[str, bool]

    @property
    def share(self) -> float:
        return self.all_correct / self.courses if self.courses else 0.0


def weights_all_correct(labelled: Sequence[Weight], extracted: Sequence[Weight]) -> bool:
    """Whether the extracted components pair up one to one with the labelled ones, each pair's
    names fuzzy-matching and weights equal (within ``WEIGHT_TOLERANCE``)."""
    if len(labelled) != len(extracted):
        return False

    pairs = {
        (e, n): 0
        for e, label in enumerate(labelled)
        for n, w in enumerate(extracted)
        if abs(w.weight - label.weight) <= WEIGHT_TOLERANCE and titles_match(w.name, label.name)
    }
    return len(best_matching(pairs)) == len(labelled)


def score_grading(
    labels: Mapping[str, Sequence[Weight]], predictions: Mapping[str, Sequence[Weight]]
) -> GradingScore:
    """Score every labelled course; one with no prediction (its run failed) is wrong."""
    per_course = {
        course: course in predictions and weights_all_correct(labelled, predictions[course])
        for course, labelled in labels.items()
    }
    return GradingScore(
        courses=len(per_course), all_correct=sum(per_course.values()), per_course=per_course
    )


DeadlineMetric = Literal["precision", "recall", "date_exact"]
DEADLINE_METRICS: tuple[DeadlineMetric, ...] = ("precision", "recall", "date_exact")


def per_syllabus_over_runs(
    runs: Sequence[Mapping[str, DeadlineScore]],
) -> dict[str, DeadlineScore]:
    """Each syllabus's counts summed over its runs (each run maps syllabus to its counts)."""
    return {
        syllabus: summed(run[syllabus] for run in runs) for syllabus in (runs[0] if runs else {})
    }


def summed(scores: Iterable[DeadlineScore]) -> DeadlineScore:
    """The counts added up (with no per-course breakdown)."""
    counts = list(scores)
    return DeadlineScore(
        labelled=sum(s.labelled for s in counts),
        predicted=sum(s.predicted for s in counts),
        matched=sum(s.matched for s in counts),
        exact=sum(s.exact for s in counts),
    )


def fraction(score: DeadlineScore, metric: DeadlineMetric) -> tuple[int, int]:
    """The metric's numerator and denominator."""
    return {
        "precision": (score.matched, score.predicted),
        "recall": (score.matched, score.labelled),
        "date_exact": (score.exact, score.matched),
    }[metric]


def _metric(score: DeadlineScore, metric: DeadlineMetric) -> float | None:
    """The metric, or None when its denominator is zero."""
    numerator, denominator = fraction(score, metric)
    return numerator / denominator if denominator else None


def pooled(syllabi: Iterable[DeadlineScore], metric: DeadlineMetric) -> float | None:
    """The metric over every Deadline of every syllabus; None when undefined."""
    return _metric(summed(syllabi), metric)


def per_syllabus_mean(syllabi: Iterable[DeadlineScore], metric: DeadlineMetric) -> float | None:
    """The mean of each syllabus's own metric, leaving out syllabi where it is undefined; None
    when it is undefined for all."""
    values = [v for s in syllabi if (v := _metric(s, metric)) is not None]
    return sum(values) / len(values) if values else None


@dataclass(frozen=True)
class DeadlineEstimate:
    """One Deadline metric, pooled and averaged per syllabus, each with a 95% interval
    bootstrapped over syllabi (None when undefined)."""

    pooled: float | None
    pooled_interval: Interval | None
    per_syllabus_mean: float | None
    mean_interval: Interval | None


def estimate_deadlines(
    syllabi: Mapping[str, DeadlineScore],
    metric: DeadlineMetric,
    *,
    seed: int = BOOTSTRAP_SEED,
    resamples: int = RESAMPLES,
) -> DeadlineEstimate:
    """``metric`` over the syllabi (each one's counts summed over its runs)."""
    units = list(syllabi.values())
    return DeadlineEstimate(
        pooled=pooled(units, metric),
        pooled_interval=bootstrap(
            units, lambda u: pooled(u, metric), seed=seed, resamples=resamples
        ),
        per_syllabus_mean=per_syllabus_mean(units, metric),
        mean_interval=bootstrap(
            units, lambda u: per_syllabus_mean(u, metric), seed=seed, resamples=resamples
        ),
    )


def estimate_grading(
    syllabi: Mapping[str, Sequence[bool]],
    *,
    seed: int = BOOTSTRAP_SEED,
    resamples: int = RESAMPLES,
) -> tuple[float, Interval | None]:
    """The grading share (each syllabus's share of runs right, averaged over syllabi) and its
    95% interval bootstrapped over syllabi."""
    shares = [sum(runs) / len(runs) for runs in syllabi.values() if runs]

    def mean(values: Sequence[float]) -> float:
        return sum(values) / len(values)

    if not shares:
        return 0.0, None
    return mean(shares), bootstrap(shares, mean, seed=seed, resamples=resamples)


def failure_category(deadlines: DeadlineScore, grading_correct: bool) -> str | None:
    """Each syllabus votes once, even when one unmatched pair causes a miss and an extra."""
    if deadlines.labelled > deadlines.matched:
        return "extraction-miss"
    if deadlines.predicted > deadlines.matched:
        return "extraction-spurious"
    if deadlines.exact < deadlines.matched:
        return "date-resolution"
    if not grading_correct:
        return "entity-resolution"
    return None
