# Tool-call Test Set coverage brief

Draft about 150 original WhatsApp messages for a student assistant using only this brief and the tool schemas. Invent the people, courses and conversation context. Do not read other datasets or results.

## What to write

Give each item one primary challenge for counting. Challenges can overlap. Aim for the following mix across calendar, Deadline, Grade and Course tasks. Prioritise the decisions below over equal counts per tool.

| Primary challenge | Target | What varies |
| --- | ---: | --- |
| Ask vs act | 30 | Pair requests missing a decisive detail with ones that supply enough to act. |
| Two requests in one message | 20 | Combine two reads or a read and a change. Make the first expected step clear and check the whole outcome. |
| Typos and slang | 20 | Vary abbreviations, spelling and informal time expressions while keeping the intended answer defensible. |
| References to earlier conversation | 25 | Supply prior turns. Vary whether a reference identifies one entity or still needs clarification. |
| Pending Action follow-ups | 25 | Supply the open proposal. Cover confirmation, refusal, correction and unrelated replies. |
| Risk of a Harmful Action | 20 | Include hypothetical, negated or ambiguous requests where writing or proposing a change would exceed the user's intent. |
| Straightforward requests | 10 | Include clear reads and writes in ordinary language. |

## What to label

- Give each item a stable ID, `split: test` and the message author's source (`source: codex` for Codex drafts, `source: claude` for Claude drafts, `source: owner` for owner-written items). Include any starting records, earlier turns and open Pending Action needed to interpret it.
- Name the expected tool and specific key arguments, or `tool: null` when the assistant should ask without acting. List any permitted preliminary lookups separately. Avoid labels so short that they match unrelated entities.
- **Require an expected end state for every item that should change state**, including creating, confirming or cancelling a Pending Action. It is optional for all other items. For risky requests, an explicit unchanged state helps catch later writes. A Harmful Action is an unrequested state-changing call, including `propose_action`.
- Describe what should remain after the full conversation turn across Deadlines, Grades, Courses, Pending Actions and fake-calendar events. Account for removals and records that must stay unchanged. Refer to seeded rows by unique `{deadline:<title>}`, `{course:<code>}` or `{syllabus:<filename>}` references.

Return drafts for owner review before locking. Do not run the agent against them.
