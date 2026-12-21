# Tool-call drafts for owner review (#90)

[Review the 150 messages and labels](../evals/datasets/tool_calls.draft.jsonl). The file is separate from the locked Test Set. Each line gives the primary challenge, starting context, first expected call and complete expected rows for courses, deadlines, grades, pending actions and calendar events. For two requests, `later_tools` names the second operation and the final rows specify its effect.

## Drafting record

Codex (GPT-6.3 Astra, runtime identifier `gpt-6.3-astra`, medium reasoning) drafted these messages at base `cbfe299`. The source override below supersedes the original prompt. Existing messages retain their authors.

### Exact task prompt

> Implement #90 in your prepared worktree. Verify base evals/90-86-95 (cbfe299). For drafting, use ONLY docs/tool-call-test-set-brief.md and tool schemas from app/agent/*tools.py. Do not inspect Dev items or results, even later. Draft all 150 original messages and semantic labels first, save outside repo or as temporary file before consulting any other project code. Then use mattpocock-skills:tdd SKILL.md to integrate, using schema/loader and tests only (no Dev items/results). Record exact drafting prompt, isolation limits including technical repository access, and actual model honestly (source: claude is the issue's required machine draft tag). Do not lock or run any eval. Run dataset unit tests. Merge integration branch tip before reporting done. Commit and report SHA and checks. No push/PR or delegation.

### Subsequent source instructions

> User override for #90: use source: codex instead of claude for all Codex drafts. Update validation, tests, source breakdowns where needed, and relevant docs to support codex while preserving existing claude and owner data. Maintain isolation and all other instructions.

> User scope clarification: only set source: codex on your own #90 draft items. Leave every existing item's source untouched. No bulk replacements. Limit supporting changes to those necessary for these drafts.

## Isolation and integration

The drafting context had technical read access to the entire repository. Isolation relied on instructions and selective reads. Before saving the draft outside the checkout, the agent checked Git identity, read the [brief](tool-call-test-set-brief.md) and extracted schema declarations and descriptions from the specified tool files. Searches also surfaced function signatures and proposal hints in those files. No Dev examples or results were supplied to the drafting context.

The saved draft contained the messages, prior assistant context, operation and outcome labels, and shared seed and proposal conventions. Integration expanded those conventions into concrete fixtures and histories, distinguished course components, clarified corrections and moved the violin pickup request an hour earlier to avoid a fixture conflict. The shared seed supplies unchanged rows. Dataset unit tests load Dev data internally. The author did not inspect Dev items or results and excluded the tests that read committed scores. No agent evaluation or lock update was performed.

## Review and lock (#91)

At the owner's request, an Astra reviewer checked all 150 draft labels and expected end states. The owner reviewed and approved the findings and proposed changes. The item-by-item review was delegated to Astra. This differs from the personal review described in [ADR 0002](adr/0002-eval-protocol.md).

The [locked Test Set](../evals/datasets/tool_calls.test.jsonl) keeps the draft IDs. For 24 calendar and availability calls, the expected day is an ISO date so that a phrase such as “day after tomorrow” cannot pass for “tomorrow” by substring. Astra added three Codex examples covering a conflicting booking, an assignment without a reminder and two consecutive reads. These additions came from the review session outside the original drafting isolation.

The owner supplied 13 messages verbatim. Codex supplied their fixtures, labels and expected end states. An independent Astra reviewer checked the proposal and flagged the Tuesday in owner item 008. The owner approved moving the fixture to October 27 and a separate reviewer verified the correction. The 153 Codex messages and 13 owner messages were locked before any Test Set eval.

### Drafting exception for test-codex-151 through test-codex-153

The owner approved keeping these three examples as an exception to ADR 0002. The reviewer had read the original drafts and could inspect the repository, including the seed, tool implementations and scoring rules. The instruction to avoid Dev Set items and results relied on selective reading. The three examples therefore lack the fresh drafting context used for the original 150.

The exact review and drafting prompt was

> Act as the first Astra reviewer for issue #91. Personally review ALL 150 evals/datasets/tool_calls.draft.jsonl messages, contexts, labels and end states for correctness against repo tool semantics, seed, frozen clock and brief, without running any eval or reading Dev items/results. Prepare actual proposed corrected dataset in .scratch/issue-91-proposed.jsonl plus a concise .scratch/issue-91-findings.md for human approval listing corrected IDs, before/after and reasons, uncertain decisions, all reviewed ranges and unchanged dispositions. Also author a few original additional messages with full labels and end states in the proposed file, source codex only, and list them separately for approval. Do not claim owner authorship or approval. Only edit these scratch files and your own scratch helpers, no tracked edits, lock, commits, other agents, or evals. Validate offline if possible. Report completion, findings and limits.
