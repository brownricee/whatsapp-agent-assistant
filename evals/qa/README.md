# Syllabus Q&A eval

`make evals` runs `python -m evals.qa --split dev` after the extraction evals. It needs
`VOYAGE_API_KEY` and the private files. Without them it skips and prints why.

- Questions: `private/datasets/qa.json`, one object per question: `id`, `split`, `source`,
  `pdf`, `question`, `answer` (the reference answer) and `reference` (`section`, or null for
  text under no heading, and `page`). Claude drafted the Dev Set questions from the five Dev Set
  syllabi. The owner corrects them before the numbers are trusted.
- Each syllabus is ingested as a sent PDF is, Deadlines and grading included, so the agent
  answers grading and Deadline questions from what extraction stored.
- What a run measures: hit rate at 5 for hybrid, vector-only and keyword-only search, and the
  agent's hybrid answers graded correct, partial or wrong by `EVAL_JUDGE_MODEL`. See
  `runner.py` for the details.

## Judge validation

Have the owner grade hybrid answers before showing them any judge verdicts. Store a JSON array
in `private/datasets/qa-owner.json` with 20 `tune` and 40 `measure` rows (#97). Give each answer
a unique ID. Use only the `tune` group to adjust `judge.RUBRIC`. Include the source section or
page in the reference. One invented row looks like this:

```json
{"id":"q01","split":"measure","item":{"question":"When is lab?","reference":"Schedule says Friday.","answer":"Monday."},"owner":"wrong"}
```

When that file exists, every run measures the judge afresh: 40 grades plus three bias probes,
43 extra calls. It writes weighted κ, the confusion matrix and the probe results into the Q&A
results files. Until the file exists, the results record κ as null and say why. Use judged
grades for decisions only when `judge.accepted` is true.

`python -m evals.qa.grading_pack build` makes the blind pack and its seeded split from runner
detail files. `python -m evals.qa.grading_pack owner` turns the pack and a `{id: grade}` object
into `qa-owner.json` and records who graded (`--grader`), which every results file names. The
current grades and verdict are in DECISIONS.md (#97).

Run `python -m pytest tests/unit/test_eval_qa.py tests/unit/test_eval_qa_hits.py
tests/unit/test_eval_qa_pack.py` for offline examples, and `tests/integration/test_eval_qa.py` for a scripted end-to-end run.
