# Extraction evals, 2026-12-20

Split: dev

Model `claude-haiku-5-5`. 5 private syllabi, k = 3 runs each. A predicted Deadline matches a labelled one with the same type, a date within a day and a fuzzy title match, one to one (the most matches, then the most on the same day). A course's grading is right when its extracted Grading Components pair up with the labelled ones, names matching and every weight equal, none missing or extra.

Pooled counts every Deadline of every run together; per syllabus averages each syllabus's own score (one leaving the metric undefined is left out); grading is only per syllabus, each one's share of runs right. The 95% intervals are bootstrapped over syllabi (seed 80, 10000 resamples).

Cost: $0.0399, from this run's `agent_runs` rows at the prices in `evals/config.py`.

| Metric | Counts | Pooled [95% CI] | Per syllabus [95% CI] |
|---|---|---|---|
| Deadline precision | 87.0% (60/69) | 87.0% [60.0, 100.0] | 84.4% [60.0, 100.0] |
| Deadline recall | 87.0% (60/69) | 87.0% [50.0, 95.2] | 67.1% [23.3, 97.8] |
| Date-exact match | 100.0% (60/60) | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] |
| Grading weights all correct | 86.7% (13/15) | - | 86.7% [60.0, 100.0] |

## By syllabus (counts summed over the 3 runs)

| Syllabus | Labelled | Predicted | Matched | Same day | Weights all correct |
|---|---|---|---|---|---|
| cs303e-fall2018 | 3 | 0 | 0 | 0 | 3/3 |
| cs324e-fall2021 | 0 | 0 | 0 | 0 | 3/3 |
| ee306-fall2019 | 45 | 45 | 42 | 42 | 3/3 |
| m340l-fall2026 | 12 | 15 | 9 | 9 | 3/3 |
| cs314-fall2012 | 9 | 9 | 9 | 9 | 1/3 |

Variant: haiku

## Failure categories

One proposal per failed item per repeat, subject to owner review.

| Category | Count |
|---|---:|
| wrong-tool | 0 |
| ask-vs-act | 0 |
| date-resolution | 0 |
| entity-resolution | 2 |
| harmful-extra-call | 0 |
| extraction-miss | 7 |
| extraction-spurious | 0 |
| scorer-error | 0 |
| label-error | 0 |
