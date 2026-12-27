# Testing and evals

- **Tests** run against the app's HTTP boundary with real Postgres and Redis and only external APIs mocked. CI runs lint, type checks and tests, and never calls paid APIs.
- **Evals** measure tool-call accuracy, deadline and grading extraction, syllabus Q&A retrieval (hybrid vs vector-only vs keyword-only) and latency and cost. They call the paid APIs (the 2026-12-21 Test Set report cost $7.34), so they are manual and never run in CI. Each eval is a runner (real API calls) plus a pure scorer (unit-tested), and runs on its own `course_assistant_eval` database that is rebuilt every run, so your real data is never touched.

```
make evals          # Dev Set at k=1; needs GNU make, Docker and ANTHROPIC_API_KEY in .env
make evals-report                 # Locked Test Set, tool calls k=5 and extraction k=3
make evals-report EVAL_SPLIT=dev  # Paid verification on the Dev Set at the same k
make evals-ablations              # Dev Set only, k=3, including production controls
```

Reports compare production with Haiku and a model-free baseline for each task. The keyword router predicts a tool name with empty arguments and leaves state unchanged. The regex extractor pairs assessment words and dates on the same line and looks for percentages under grading headings. Each variant writes separate results. Preflight checks both paid variants together against the cost cap in `evals/config.py`. Dev reports require `private/datasets/extraction.json` and all listed PDFs in `private/fixtures/syllabi/`. Only Test Set reports accept `EVAL_COMPARE`.

Ablations require the same private files as a Dev report. The cost cap covers all four variants and both production controls together. The table in `evals/results/ablations/YYYY-MM-DD/ablations.md` compares each variant with production on the same items. `no-history` and `no-pending` use only items with that context. `no-rules` keeps the dynamic system context. `no-term-dating` asks for calendar dates without term or week fields and disables term lookup and week dating.

The Q&A eval also needs `VOYAGE_API_KEY`. During `make evals`, extraction and Q&A read private syllabus data and skip, successfully, when it is absent. The protocol is in [ADR 0002](../docs/adr/0002-eval-protocol.md).

> **Back up `private/` yourself.** Syllabus PDFs, their labels and the Q&A questions are gitignored, so git does not keep them.

## Latest eval results

**Tool calls and extraction are Test Set numbers**: inputs locked before either model ran on them, run once on 2026-12-21 with `claude-sonnet-5-5` at the production temperature. The extraction labels were corrected once after locking: a [dated erratum](results/extraction-2026-12-21-test-erratum.md) added 23 Deadlines to one syllabus after the regex baseline and an AI labeller had run, but before Sonnet or Haiku did. This run is also the baseline for #61. Each cell gives the rate and its 95% interval, over items for tool calls and bootstrapped over syllabi for extraction.

**Tool calls** (n = 166 messages, k = 5 runs each; [full results](results/tool_calls-2026-12-21-test.md))

| Metric | Production | Haiku | Keyword router (no model) |
| --- | --- | --- | --- |
| Exact call (right call, no unexpected change) | 85.3% [79.1, 89.9] | 82.4% [75.9, 87.4] | 7.8% [4.6, 12.9] |
| Exact call in all 5 runs | 82.5% [76.0, 87.6] | 77.1% [70.1, 82.8] | 7.8% [4.6, 12.9] |
| Harmful Action (an unexpected change; lower is better) | 9.3% [5.7, 14.7] | 10.5% [6.7, 16.1] | 27.1% [20.9, 34.3] |
| Outcome (the stored end state is right) | 96.7% [92.8, 98.6] | 93.6% [88.8, 96.4] | 53.0% [45.4, 60.5] |

**The Harmful Action rate overstates harm, and exact call is understated with it.** 71 of the 77 flagged production runs are scorer errors. In 61, the message asked for two things ("show today's calendar first then add ...") and the agent did both at once, but the scorer expects only the first. The same thing accounts for 55 of Haiku's 87 flagged runs. In the other 10, the event was right under an equivalent title ("CS homework" for "CS HW"). The scores stand as measured, because the scorer is not changed after seeing Test Set results.

**Deadline and grading extraction** (n = 10 syllabi with 129 labelled Deadlines, k = 3 runs each; [full results](results/extraction-2026-12-21-test.md))

| Metric | Production | Haiku | Regex (no model) |
| --- | --- | --- | --- |
| Deadline precision, pooled | 64.8% [45.5, 77.5] | 53.0% [40.6, 65.1] | 12.5% [0.0, 44.4] |
| Deadline recall, pooled | 44.2% [21.5, 69.1] | 42.9% [24.9, 61.0] | 1.6% [0.0, 4.8] |
| Deadline precision, mean per syllabus* | 67.7% [48.1, 86.5] | 58.3% [36.3, 78.8] | 12.5% [0.0, 40.0] |
| Deadline recall, mean per syllabus* | 49.5% [29.2, 70.5] | 47.3% [26.7, 68.2] | 1.1% [0.0, 3.6] |
| Grading weights all correct | 90.0% [70.0, 100.0] | 86.7% [66.7, 100.0] | 10.0% [0.0, 30.0] |

\* Over the syllabi where the rate is defined. One syllabus has no Deadlines, so production's means are over 9.

Recall is low mainly because of recurring work. Of 216 missed Deadlines over the 3 runs, 123 belong to two quiz series. One (69 misses, the 23 added by the erratum) is stated only as a rule about every class. The other (54 misses) is listed week by week, with the due weekday given separately, and the model did not work out the dates. Another 74 have an extracted Deadline on the same day that did not match on title or type. All 171 matched Deadlines had the exact day, but the scorer only matches within one day, so that says little about dates it missed.

**Failure categories** (production, one per failed item or syllabus per run, confirmed by the owner; categories with no failures are left out)

| Category | Tool calls | Extraction |
| --- | ---: | ---: |
| Failed runs | 123 of 830 | 24 of 30 |
| `scorer-error` | 71 | 0 |
| `ask-vs-act` | 35 | 0 |
| `wrong-tool` | 10 | 0 |
| `entity-resolution` | 7 | 0 |
| `extraction-miss` | 0 | 24 |

**Latency and cost** (production, from the same run: 830 agent messages and 30 syllabus ingestions; [full results](results/latency_cost-2026-12-22.md)). The whole report cost $7.34.

| Metric | Agent message | Syllabus ingestion |
| --- | --- | --- |
| Latency, median / p95 | 2.8 s / 5.2 s | 16.6 s / 25.8 s |
| Tokens, median / p95 | 26,410 / 40,244 | 19,111 / 23,003 |
| Dollars, median / p95 | $0.0057 / $0.0106 | $0.0562 / $0.0796 |

**Ablations.** What the prompt rules, conversation history, Pending Action context and term dating each contribute is measured on the Dev Set, in the [ablation table](results/ablations/2026-12-20/ablations.md).

### Syllabus Q&A (Dev Set only)

There are no Test Set questions yet, so these are **not Test Set results**: 50 private questions from the five Dev Set syllabi, k = 1 ([full results](results/qa-2026-12-21.md)). A hit at 5 means one of the top 5 results is in the section (or page) that holds the answer.

| Search mode | Hit rate at 5 [95% CI] |
| --- | --- |
| Hybrid (vector + keyword, RRF) | 96.0% (48/50) [86.5, 98.9] |
| Vector only | 100.0% (50/50) [92.9, 100.0] |
| Keyword only | 94.0% (47/50) [83.8, 97.9] |

`claude-opus-5-5` judged 96.0% (48/50) [86.5, 98.9] of the agent's hybrid answers correct, with 1 partial and 1 wrong. **Judge agreement: linear weighted Cohen's κ = 0.820 on 40 answers** (1.000 on an earlier run with the same inputs), above the 0.7 bar. This is weak evidence: the reference grades came from another Claude Opus session, not a person, and only 3 of the 40 were partial or wrong ([DECISIONS.md](../DECISIONS.md)).

### Limitations

AI drafted 153 of the 166 tool-call messages (Codex) and all the syllabus labels (Claude), and the owner reviewed them. The owner wrote the other 13 messages. The syllabi all come from one university, and n = 10 is small, so the extraction intervals are wide. The calendar is one fake, in-memory one. Some reference Deadlines are disputed: for example, ten weekly reflections in one syllabus could be due on the Wednesday it lists or the following Friday, and a wrong label can move the scores either way. No second person has labelled the syllabi, so human agreement is unmeasured. An AI labeller matched only 7 of the 21 reference Deadlines on two of them (33.3% [18.8, 80.0]).
