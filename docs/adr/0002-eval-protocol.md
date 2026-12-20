# Decide changes on a locked Test Set

The first 109 tool-call items and five syllabi are the **Dev Set**. We saw tool-call results before adjusting some labels and developed the extraction matcher with syllabi in view. Those examples are useful for debugging, relabelling and prompt tuning. They can no longer tell us how well a change works on unseen inputs. Only **Test Set** scores support published claims or acceptance decisions.

## Before the first run

Commit the [coverage brief](../tool-call-test-set-brief.md) before writing any items. Give drafting subagents only that brief and the tool schemas. Use fresh contexts with no exposure to Dev Set items or results. Record the drafting prompt and the limit of this isolation together. The subagents could technically read the repository. The owner checks every label and contributes original messages. Keep the author of each message (`claude`, `codex` or `owner`) even if someone else corrects its label.

Draw ten syllabi from UT Austin's public syllabus search. Commit the random seed and redraw rules before drawing. Stratify the course listing by college and semester across roughly the last four years. Follow the seeded order, including for replacements. **Redraw only if there is no PDF or it has no extractable text.** Keep difficult layouts and syllabi with zero Deadlines. (#88 also redraws a byte-identical copy of a Dev Set syllabus or an earlier pick, so the sample is drawn without replacement; see DECISIONS.md.)

Fetch only drawn courses, seconds apart (about 10–30 requests). If login blocks access, search for a public copy matching the same department, course number and semester. Commit a manifest with draw order, URL, SHA-256 and whether each copy came from that fallback. Keep PDFs in the gitignored private fixtures folder. The owner checks and approves the drafted extraction labels before extraction runs.

Label and approve each Test Set before running anything against it, including baselines. Record each file's SHA-256 in the lock and check it before paid runs. A mismatch fails the check. Never tune against the Test Set. Record a genuine correction as an erratum with date, item ID and reason, and update the lock so the change is visible.

## Runs and decisions

Everyday runs use the Dev Set at k=1. Report runs repeat at production temperature because identical inputs can give different answers. Use k=5 for tool calls and k=3 for extraction. Record split, variant, k and each item's result in each repeat. Report n and 95% confidence intervals (CIs) with rates. Use Wilson intervals for tool calls and include pass^k, the fraction of items that pass every repeat. Bootstrap whole syllabi for extraction so Deadlines from one document stay together. Record the bootstrap seed and resample count.

Write down the acceptance rule before running the comparison. Pair results by item ID on the same locked split, keeping each item's repeats together. Record the SHA-256 digest of each locked dataset in its Test Set report. Preflight checks the baseline against the current lock. Refuse comparisons when either digest is missing or changed. Bootstrap paired differences (after minus before), using syllabi as the extraction pairs.

For #61, retain the 2026-12-19 tool-call results as superseded and establish a fresh Test Set baseline. Post the rule on #61 before the after run. The Harmful Action rate must stay flat or fall. No item free of Harmful Actions in every baseline repeat may have one in any after repeat. For each of exact-call match, outcome correctness, extraction precision and extraction recall, the lower bound of the 95% paired-bootstrap CI on the difference must exceed −2 percentage points. Equality fails. Count token savings only if all checks pass. Print the verdict with its numbers.
