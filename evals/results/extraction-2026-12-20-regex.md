# Extraction evals, 2026-12-20

Split: dev

Model `none`. 5 private syllabi, k = 3 runs each. A predicted Deadline matches a labelled one with the same type, a date within a day and a fuzzy title match, one to one (the most matches, then the most on the same day). A course's grading is right when its extracted Grading Components pair up with the labelled ones, names matching and every weight equal, none missing or extra.

Pooled counts every Deadline of every run together; per syllabus averages each syllabus's own score (one leaving the metric undefined is left out); grading is only per syllabus, each one's share of runs right. The 95% intervals are bootstrapped over syllabi (seed 80, 10000 resamples).

Cost: $0.0000, from this run's `agent_runs` rows at the prices in `evals/config.py`.

| Metric | Counts | Pooled [95% CI] | Per syllabus [95% CI] |
|---|---|---|---|
| Deadline precision | 72.7% (48/66) | 72.7% [20.0, 100.0] | 68.6% [20.0, 100.0] |
| Deadline recall | 69.6% (48/69) | 69.6% [16.7, 85.7] | 51.2% [8.3, 93.3] |
| Date-exact match | 100.0% (48/48) | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] |
| Grading weights all correct | 0.0% (0/15) | - | 0.0% [0.0, 0.0] |

## By syllabus (counts summed over the 3 runs)

| Syllabus | Labelled | Predicted | Matched | Same day | Weights all correct |
|---|---|---|---|---|---|
| cs303e-fall2018 | 3 | 0 | 0 | 0 | 0/3 |
| cs324e-fall2021 | 0 | 0 | 0 | 0 | 0/3 |
| ee306-fall2019 | 45 | 42 | 36 | 36 | 0/3 |
| m340l-fall2026 | 12 | 15 | 3 | 3 | 0/3 |
| cs314-fall2012 | 9 | 9 | 9 | 9 | 0/3 |

Variant: regex

## Failure categories

One proposal per failed item per repeat, subject to owner review.

| Category | Count |
|---|---:|
| wrong-tool | 0 |
| ask-vs-act | 0 |
| date-resolution | 0 |
| entity-resolution | 6 |
| harmful-extra-call | 0 |
| extraction-miss | 9 |
| extraction-spurious | 0 |
| scorer-error | 0 |
| label-error | 0 |
