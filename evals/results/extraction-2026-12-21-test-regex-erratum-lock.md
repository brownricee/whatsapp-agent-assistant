# Extraction evals, 2026-12-21

Split: test

Model `none`. 10 private syllabi, k = 3 runs each. A predicted Deadline matches a labelled one with the same type, a date within a day and a fuzzy title match, one to one (the most matches, then the most on the same day). A course's grading is right when its extracted Grading Components pair up with the labelled ones, names matching and every weight equal, none missing or extra.

Pooled counts every Deadline of every run together; per syllabus averages each syllabus's own score (one leaving the metric undefined is left out); grading is only per syllabus, each one's share of runs right. The 95% intervals are bootstrapped over syllabi (seed 80, 10000 resamples).

Cost: $0.0000, from this run's `agent_runs` rows at the prices in `evals/config.py`.

| Metric | Counts | Pooled [95% CI] | Per syllabus [95% CI] |
|---|---|---|---|
| Deadline precision | 12.5% (6/48) | 12.5% [0.0, 44.4] | 12.5% [0.0, 40.0] |
| Deadline recall | 1.6% (6/387) | 1.6% [0.0, 4.8] | 1.1% [0.0, 3.6] |
| Date-exact match | 100.0% (6/6) | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] |
| Grading weights all correct | 10.0% (3/30) | - | 10.0% [0.0, 30.0] |

## By syllabus (counts summed over the 3 runs)

| Syllabus | Labelled | Predicted | Matched | Same day | Weights all correct |
|---|---|---|---|---|---|
| test-01-arh321-2025-spring | 15 | 12 | 0 | 0 | 0/3 |
| test-02-sw312-2023-fall | 48 | 6 | 0 | 0 | 0/3 |
| test-03-hdo330-2023-spring | 12 | 3 | 0 | 0 | 3/3 |
| test-04-edu325-2025-fall | 75 | 3 | 0 | 0 | 0/3 |
| test-05-ib376-2026-fall | 78 | 0 | 0 | 0 | 0/3 |
| test-06-geo376l-2026-spring | 3 | 3 | 0 | 0 | 0/3 |
| test-07-phm295r-2024-fall | 63 | 6 | 6 | 6 | 0/3 |
| test-08-n255d-2024-spring | 0 | 0 | 0 | 0 | 0/3 |
| test-09-inf384m-2025-spring | 36 | 12 | 0 | 0 | 0/3 |
| test-10-ari318k-2023-fall | 57 | 3 | 0 | 0 | 0/3 |

Variant: regex

Run with the #98 report on the current lock (129 Deadlines). The [earlier run](extraction-2026-12-21-test-regex.md) of the same date used the lock before the #107 erratum (106 Deadlines) and is kept as it was.
Model errors: 0

## Failure categories

One proposal per failed item per repeat, subject to owner review.

| Category | Count |
|---|---:|
| wrong-tool | 0 |
| ask-vs-act | 0 |
| date-resolution | 0 |
| entity-resolution | 3 |
| harmful-extra-call | 0 |
| extraction-miss | 27 |
| extraction-spurious | 0 |
| scorer-error | 0 |
| label-error | 0 |

## Blind Astra agreement with owner labels

AI labels scored once against the locked owner reference on two Test Set syllabi. This does not measure agreement between two people. With only two syllabi, bootstrap intervals are descriptive.

| Metric | Counts | Pooled [95% CI] | Per syllabus [95% CI] |
|---|---|---|---|
| Deadline precision | 25.9% (7/27) | 25.9% [15.8, 50.0] | 32.9% [15.8, 50.0] |
| Deadline recall | 33.3% (7/21) | 33.3% [18.8, 80.0] | 49.4% [18.8, 80.0] |
| Date-exact match | 100.0% (7/7) | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] |
