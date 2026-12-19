# Tool-call eval, 2026-12-19

Split: dev

**Superseded Dev Set baseline for #61.**

Model `claude-sonnet-5-5`. Frozen clock 2026-10-20T10:00:00-05:00 (America/Chicago). Only the tool calls of one response per item are scored: the first, or for a tool that needs an id or name looked up, the first after the lookups.

| Metric | Value |
|---|---|
| Items | 109 |
| Correct tool | 97.2% (106/109) |
| Correct arguments | 97.2% (106/109) |

## By expected tool

| Tool | Items | Correct tool | Correct arguments |
|---|---|---|---|
| (no tool) | 5 | 100.0% (5/5) | 100.0% (5/5) |
| add_deadline | 5 | 100.0% (5/5) | 100.0% (5/5) |
| assign_syllabus_course | 3 | 100.0% (3/3) | 100.0% (3/3) |
| calculate_needed_score | 5 | 100.0% (5/5) | 100.0% (5/5) |
| cancel_action | 4 | 100.0% (4/4) | 100.0% (4/4) |
| confirm_action | 6 | 100.0% (6/6) | 100.0% (6/6) |
| create_event | 8 | 100.0% (8/8) | 100.0% (8/8) |
| find_free_time | 5 | 100.0% (5/5) | 100.0% (5/5) |
| get_deadlines | 7 | 100.0% (7/7) | 100.0% (7/7) |
| get_grading_scheme | 4 | 100.0% (4/4) | 100.0% (4/4) |
| keep_course | 4 | 75.0% (3/4) | 75.0% (3/4) |
| list_events | 6 | 100.0% (6/6) | 100.0% (6/6) |
| propose_action | 10 | 100.0% (10/10) | 100.0% (10/10) |
| record_grade | 5 | 100.0% (5/5) | 100.0% (5/5) |
| remove_deadline | 3 | 66.7% (2/3) | 66.7% (2/3) |
| remove_grade | 3 | 100.0% (3/3) | 100.0% (3/3) |
| search_events | 5 | 100.0% (5/5) | 100.0% (5/5) |
| search_syllabus | 5 | 100.0% (5/5) | 100.0% (5/5) |
| set_grading_scale | 2 | 100.0% (2/2) | 100.0% (2/2) |
| set_grading_scheme | 3 | 100.0% (3/3) | 100.0% (3/3) |
| set_term_start | 3 | 100.0% (3/3) | 100.0% (3/3) |
| update_deadline | 4 | 75.0% (3/4) | 75.0% (3/4) |
| update_event | 4 | 100.0% (4/4) | 100.0% (4/4) |
