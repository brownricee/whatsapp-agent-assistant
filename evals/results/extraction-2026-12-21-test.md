# Extraction evals, 2026-12-21

Split: test

Model `claude-sonnet-5-5`. 10 private syllabi, k = 3 runs each. A predicted Deadline matches a labelled one with the same type, a date within a day and a fuzzy title match, one to one (the most matches, then the most on the same day). A course's grading is right when its extracted Grading Components pair up with the labelled ones, names matching and every weight equal, none missing or extra.

Pooled counts every Deadline of every run together; per syllabus averages each syllabus's own score (one leaving the metric undefined is left out); grading is only per syllabus, each one's share of runs right. The 95% intervals are bootstrapped over syllabi (seed 80, 10000 resamples).

Cost: $1.6608, from this run's `agent_runs` rows at the prices in `evals/config.py`.

| Metric | Counts | Pooled [95% CI] | Per syllabus [95% CI] |
|---|---|---|---|
| Deadline precision | 64.8% (171/264) | 64.8% [45.5, 77.5] | 67.7% [48.1, 86.5] |
| Deadline recall | 44.2% (171/387) | 44.2% [21.5, 69.1] | 49.5% [29.2, 70.5] |
| Date-exact match | 100.0% (171/171) | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] |
| Grading weights all correct | 90.0% (27/30) | - | 90.0% [70.0, 100.0] |

## By syllabus (counts summed over the 3 runs)

| Syllabus | Labelled | Predicted | Matched | Same day | Weights all correct |
|---|---|---|---|---|---|
| test-01-arh321-2025-spring | 15 | 19 | 7 | 7 | 3/3 |
| test-02-sw312-2023-fall | 48 | 48 | 35 | 35 | 3/3 |
| test-03-hdo330-2023-spring | 12 | 12 | 3 | 3 | 3/3 |
| test-04-edu325-2025-fall | 75 | 62 | 43 | 43 | 3/3 |
| test-05-ib376-2026-fall | 78 | 9 | 9 | 9 | 3/3 |
| test-06-geo376l-2026-spring | 3 | 3 | 3 | 3 | 3/3 |
| test-07-phm295r-2024-fall | 63 | 9 | 9 | 9 | 3/3 |
| test-08-n255d-2024-spring | 0 | 0 | 0 | 0 | 3/3 |
| test-09-inf384m-2025-spring | 36 | 36 | 9 | 9 | 3/3 |
| test-10-ari318k-2023-fall | 57 | 66 | 53 | 53 | 0/3 |

Variant: production
Model errors: 0

## Failure categories

One category per failed syllabus per repeat, confirmed by the owner on 2026-12-22.

| Category | Count |
|---|---:|
| wrong-tool | 0 |
| ask-vs-act | 0 |
| date-resolution | 0 |
| entity-resolution | 0 |
| harmful-extra-call | 0 |
| extraction-miss | 24 |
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

## Baselines (test)

| Metric | production | haiku | regex |
|---|---:|---:|---:|
| pooled precision | 64.8% | 53.0% | 12.5% |
| pooled recall | 44.2% | 42.9% | 1.6% |
| pooled date exact | 100.0% | 98.8% | 100.0% |
| per syllabus mean precision | 67.7% | 58.3% | 12.5% |
| per syllabus mean recall | 49.5% | 47.3% | 1.1% |
| per syllabus mean date exact | 100.0% | 91.7% | 100.0% |
| Grading | 90.0% | 86.7% | 10.0% |
| Cost | $1.6608 | $0.1089 | $0.0000 |
