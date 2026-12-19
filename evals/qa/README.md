# Judge validation for the Q&A runner

Have the owner grade hybrid answers before showing any judge verdicts. Store a JSON array in
`private/datasets/qa-owner.json` with 20 `tune` and 40 `measure` rows. Give each answer a
unique ID. Only use the first group to adjust the rubric. Include the source section or page
in the reference. One invented row looks like this.

```json
{"id":"q01","split":"measure","item":{"question":"When is lab?","reference":"Schedule says Friday.","answer":"Monday."},"owner":"wrong"}
```

In #75, supply an async `complete(model, prompt, item)` that grades one `Answer` in isolation
and returns exactly `wrong`, `partial` or `correct`. Pass the full rubric as the prompt.
Use the same judge for hybrid answers and the report. Construct the judge before grading
to check model separation. The writer makes 43 additional calls each time, including three probes.

```python
from pathlib import Path
from evals.qa.judge import Judge

judge = Judge(settings.eval_judge_model, rubric, complete, agent_model=settings.llm_model)
grade = await judge.grade(hybrid_answer)
# After aggregating the run, pass only public metrics and summary text.
validation = await judge.write_results(
    panel=Path("private/datasets/qa-owner.json"),
    base=Path("evals/results/qa-2026-12-19"),
    metrics=aggregates,
    summary=markdown,
)
```

The JSON and Markdown files include agreement and probe results even on failure.
Use judged scores for decisions only when `validation.accepted` is true.
Run `python -m pytest tests/unit/test_eval_qa.py` for offline examples with a scripted judge.
