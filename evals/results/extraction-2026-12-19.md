# Extraction evals, 2026-12-19

Split: dev

Model `claude-sonnet-5-5`. 5 private syllabi through ingestion. A predicted Deadline matches a labelled one with the same type, a date within a day and a fuzzy title match, one to one (the most matches, then the most on the same day). A course's grading is right when its extracted Grading Components pair up with the labelled ones, names matching and every weight equal, none missing or extra.

| Metric | Value |
|---|---|
| Deadline precision | 91.7% (22/24) |
| Deadline recall | 95.7% (22/23) |
| Date-exact match | 100.0% (22/22) |
| Grading weights all correct | 100.0% (5/5) |

## By syllabus

| Syllabus | Labelled | Predicted | Matched | Same day | Weights all correct |
|---|---|---|---|---|---|
| cs303e-fall2018 | 1 | 1 | 1 | 1 | yes |
| cs324e-fall2021 | 0 | 0 | 0 | 0 | yes |
| ee306-fall2019 | 15 | 15 | 15 | 15 | yes |
| m340l-fall2026 | 4 | 5 | 3 | 3 | yes |
| cs314-fall2012 | 3 | 3 | 3 | 3 | yes |
