# Latency and cost, 2026-12-19

From the `agent_runs` rows of this run's evals: agent runs from the tool-call eval, ingestion runs from the extraction evals. Per message: an agent message is one run; a Syllabus's ingestion is its LLM calls (detection, then extraction) summed. Tokens are every input token read, cached or not, plus output. p95 is the nearest rank.

| Metric | Agent | Ingestion |
|---|---|---|
| Messages | 109 | 5 |
| Latency median | 3.1 s | 11.0 s |
| Latency p95 | 5.3 s | 15.0 s |
| Tokens per message, median | 26,566 | 13,736 |
| Tokens per message, p95 | 40,610 | 15,622 |
| Dollars per message, median | $0.0066 | $0.0390 |
| Dollars per message, p95 | $0.0116 | $0.0480 |
| Dollars per message, mean | $0.0072 | $0.0389 |
| Dollars, total | $0.7870 | $0.1944 |

## Prices

USD per million tokens, from `evals/config.py`.

| Model | Input | Cache read | Cache write | Output |
|---|---|---|---|---|
| `claude-sonnet-5-5` | $2 | $0.1 | $2.5 | $10 |
