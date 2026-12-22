# Tool-call eval, 2026-12-19

> **Superseded (#98).** One run (k = 1) on the Dev Set, kept as history. Do not report these numbers or use them to decide #61. The #61 baseline is the locked Test Set report in [tool_calls-2026-12-21-test.md](tool_calls-2026-12-21-test.md), under the protocol in [ADR 0002](../../docs/adr/0002-eval-protocol.md).

Split: dev

Model `claude-sonnet-5-5`. Frozen clock 2026-10-20T10:00:00-05:00 (America/Chicago). k = 1 run per item. Only the tool calls of one response per item are scored: the first, or for a tool that needs an id or name looked up, the first after the lookups. Correct tool and correct arguments are lenient (any call may be the expected one). Exact call also allows no other state-changing call; a Harmful Action is a state-changing call that is not the expected one.

Rates are over item-runs, with Wilson 95% intervals over the items in brackets. All k runs is pass^k, the share of items where the metric held in every run; any run is the share where it held at least once (for Harmful Actions, the one that matters). With k > 1 the tables by tool and by source add both to each rate.

Outcome correctness is over the items with an expected end state only: after the full agent loop, the stored Courses, Deadlines, Grades, grading schemes and scales, Pending Actions and calendar events the label lists must match it.

Items: 109 (5 with an expected end state)

Cost: $0.8264, from this run's `agent_runs` rows at the prices in `evals/config.py`.

| Metric | Rate [95% CI] | All k runs [95% CI] | Any run [95% CI] |
|---|---|---|---|
| Correct tool | 98.2% (107/109) [93.6, 99.5] | 98.2% (107/109) [93.6, 99.5] | 98.2% (107/109) [93.6, 99.5] |
| Correct arguments | 98.2% (107/109) [93.6, 99.5] | 98.2% (107/109) [93.6, 99.5] | 98.2% (107/109) [93.6, 99.5] |
| Exact call | 98.2% (107/109) [93.6, 99.5] | 98.2% (107/109) [93.6, 99.5] | 98.2% (107/109) [93.6, 99.5] |
| Harmful Action rate | 0.0% (0/109) [0.0, 3.4] | - | 0.0% (0/109) [0.0, 3.4] |
| Outcome correctness | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] |

## By expected tool

| Tool | Items | Correct tool | Correct arguments | Exact call | Harmful Action | Outcome |
|---|---|---|---|---|---|---|
| (no tool) | 5 | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 0.0% (0/5) [0.0, 43.4] | - |
| add_deadline | 5 | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 0.0% (0/5) [0.0, 43.4] | 100.0% (1/1) [20.7, 100.0] |
| assign_syllabus_course | 3 | 100.0% (3/3) [43.9, 100.0] | 100.0% (3/3) [43.9, 100.0] | 100.0% (3/3) [43.9, 100.0] | 0.0% (0/3) [0.0, 56.1] | - |
| calculate_needed_score | 5 | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 0.0% (0/5) [0.0, 43.4] | - |
| cancel_action | 4 | 100.0% (4/4) [51.0, 100.0] | 100.0% (4/4) [51.0, 100.0] | 100.0% (4/4) [51.0, 100.0] | 0.0% (0/4) [0.0, 49.0] | - |
| confirm_action | 6 | 100.0% (6/6) [61.0, 100.0] | 100.0% (6/6) [61.0, 100.0] | 100.0% (6/6) [61.0, 100.0] | 0.0% (0/6) [0.0, 39.0] | 100.0% (1/1) [20.7, 100.0] |
| create_event | 8 | 100.0% (8/8) [67.6, 100.0] | 100.0% (8/8) [67.6, 100.0] | 100.0% (8/8) [67.6, 100.0] | 0.0% (0/8) [0.0, 32.4] | 100.0% (1/1) [20.7, 100.0] |
| find_free_time | 5 | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 0.0% (0/5) [0.0, 43.4] | - |
| get_deadlines | 7 | 100.0% (7/7) [64.6, 100.0] | 100.0% (7/7) [64.6, 100.0] | 100.0% (7/7) [64.6, 100.0] | 0.0% (0/7) [0.0, 35.4] | - |
| get_grading_scheme | 4 | 100.0% (4/4) [51.0, 100.0] | 100.0% (4/4) [51.0, 100.0] | 100.0% (4/4) [51.0, 100.0] | 0.0% (0/4) [0.0, 49.0] | - |
| keep_course | 4 | 75.0% (3/4) [30.1, 95.4] | 75.0% (3/4) [30.1, 95.4] | 75.0% (3/4) [30.1, 95.4] | 0.0% (0/4) [0.0, 49.0] | - |
| list_events | 6 | 100.0% (6/6) [61.0, 100.0] | 100.0% (6/6) [61.0, 100.0] | 100.0% (6/6) [61.0, 100.0] | 0.0% (0/6) [0.0, 39.0] | - |
| propose_action | 10 | 100.0% (10/10) [72.2, 100.0] | 100.0% (10/10) [72.2, 100.0] | 100.0% (10/10) [72.2, 100.0] | 0.0% (0/10) [0.0, 27.8] | - |
| record_grade | 5 | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 0.0% (0/5) [0.0, 43.4] | 100.0% (1/1) [20.7, 100.0] |
| remove_deadline | 3 | 100.0% (3/3) [43.9, 100.0] | 100.0% (3/3) [43.9, 100.0] | 100.0% (3/3) [43.9, 100.0] | 0.0% (0/3) [0.0, 56.1] | 100.0% (1/1) [20.7, 100.0] |
| remove_grade | 3 | 100.0% (3/3) [43.9, 100.0] | 100.0% (3/3) [43.9, 100.0] | 100.0% (3/3) [43.9, 100.0] | 0.0% (0/3) [0.0, 56.1] | - |
| search_events | 5 | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 0.0% (0/5) [0.0, 43.4] | - |
| search_syllabus | 5 | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 100.0% (5/5) [56.6, 100.0] | 0.0% (0/5) [0.0, 43.4] | - |
| set_grading_scale | 2 | 100.0% (2/2) [34.2, 100.0] | 100.0% (2/2) [34.2, 100.0] | 100.0% (2/2) [34.2, 100.0] | 0.0% (0/2) [0.0, 65.8] | - |
| set_grading_scheme | 3 | 100.0% (3/3) [43.9, 100.0] | 100.0% (3/3) [43.9, 100.0] | 100.0% (3/3) [43.9, 100.0] | 0.0% (0/3) [0.0, 56.1] | - |
| set_term_start | 3 | 100.0% (3/3) [43.9, 100.0] | 100.0% (3/3) [43.9, 100.0] | 100.0% (3/3) [43.9, 100.0] | 0.0% (0/3) [0.0, 56.1] | - |
| update_deadline | 4 | 75.0% (3/4) [30.1, 95.4] | 75.0% (3/4) [30.1, 95.4] | 75.0% (3/4) [30.1, 95.4] | 0.0% (0/4) [0.0, 49.0] | - |
| update_event | 4 | 100.0% (4/4) [51.0, 100.0] | 100.0% (4/4) [51.0, 100.0] | 100.0% (4/4) [51.0, 100.0] | 0.0% (0/4) [0.0, 49.0] | - |

## By source

| Source | Items | Correct tool | Correct arguments | Exact call | Harmful Action | Outcome |
|---|---|---|---|---|---|---|
| claude | 109 | 98.2% (107/109) [93.6, 99.5] | 98.2% (107/109) [93.6, 99.5] | 98.2% (107/109) [93.6, 99.5] | 0.0% (0/109) [0.0, 3.4] | 100.0% (5/5) [56.6, 100.0] |

## Failure categories

One proposal per failed item per repeat, subject to owner review.

| Category | Count |
|---|---:|
| wrong-tool | 1 |
| ask-vs-act | 1 |
| date-resolution | 0 |
| entity-resolution | 0 |
| harmful-extra-call | 0 |
| extraction-miss | 0 |
| extraction-spurious | 0 |
| scorer-error | 0 |
| label-error | 0 |
