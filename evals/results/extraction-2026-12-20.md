# Extraction evals, 2026-12-20

Split: dev

Model `claude-sonnet-5-5`. 5 private syllabi, k = 3 runs each. A predicted Deadline matches a labelled one with the same type, a date within a day and a fuzzy title match, one to one (the most matches, then the most on the same day). A course's grading is right when its extracted Grading Components pair up with the labelled ones, names matching and every weight equal, none missing or extra.

Pooled counts every Deadline of every run together; per syllabus averages each syllabus's own score (one leaving the metric undefined is left out); grading is only per syllabus, each one's share of runs right. The 95% intervals are bootstrapped over syllabi (seed 80, 10000 resamples).

Cost: $0.5762, from this run's `agent_runs` rows at the prices in `evals/config.py`.

| Metric | Counts | Pooled [95% CI] | Per syllabus [95% CI] |
|---|---|---|---|
| Deadline precision | 91.7% (66/72) | 91.7% [63.6, 100.0] | 90.0% [70.0, 100.0] |
| Deadline recall | 95.7% (66/69) | 95.7% [77.8, 100.0] | 93.8% [81.2, 100.0] |
| Date-exact match | 100.0% (66/66) | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] |
| Grading weights all correct | 100.0% (15/15) | - | 100.0% [100.0, 100.0] |

## By syllabus (counts summed over the 3 runs)

| Syllabus | Labelled | Predicted | Matched | Same day | Weights all correct |
|---|---|---|---|---|---|
| cs303e-fall2018 | 3 | 3 | 3 | 3 | 3/3 |
| cs324e-fall2021 | 0 | 0 | 0 | 0 | 3/3 |
| ee306-fall2019 | 45 | 45 | 45 | 45 | 3/3 |
| m340l-fall2026 | 12 | 15 | 9 | 9 | 3/3 |
| cs314-fall2012 | 9 | 9 | 9 | 9 | 3/3 |

Variant: production

## Failure categories

One proposal per failed item per repeat, subject to owner review.

| Category | Count |
|---|---:|
| wrong-tool | 0 |
| ask-vs-act | 0 |
| date-resolution | 0 |
| entity-resolution | 0 |
| harmful-extra-call | 0 |
| extraction-miss | 3 |
| extraction-spurious | 0 |
| scorer-error | 0 |
| label-error | 0 |

## Baselines (dev)

| Metric | production | haiku | regex |
|---|---:|---:|---:|
| pooled precision | 91.7% | 87.0% | 72.7% |
| pooled recall | 95.7% | 87.0% | 69.6% |
| pooled date exact | 100.0% | 100.0% | 100.0% |
| per syllabus mean precision | 90.0% | 84.4% | 68.6% |
| per syllabus mean recall | 93.8% | 67.1% | 51.2% |
| per syllabus mean date exact | 100.0% | 100.0% | 100.0% |
| Grading | 100.0% | 86.7% | 0.0% |
| Cost | $0.5762 | $0.0399 | $0.0000 |
