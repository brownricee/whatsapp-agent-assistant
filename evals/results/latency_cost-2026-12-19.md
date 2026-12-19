# Latency and cost, 2026-12-19

From the `agent_runs` rows of this run's evals: agent runs from the tool-call eval, ingestion runs from the extraction evals. Per message: an agent message is one run; a Syllabus's ingestion is its LLM calls (detection, then extraction) summed. Tokens are every input token read, cached or not, plus output. p95 is the nearest rank.

| Metric | Agent | Ingestion |
|---|---|---|
| Messages | 109 | 5 |
| Latency median | 2.8 s | 10.9 s |
| Latency p95 | 5.6 s | 14.3 s |
| Tokens per message, median | 26,581 | 13,274 |
| Tokens per message, p95 | 40,668 | 15,668 |
| Dollars per message, median | $0.0066 | $0.0390 |
| Dollars per message, p95 | $0.0114 | $0.0485 |
| Dollars per message, mean | $0.0073 | $0.0389 |
| Dollars, total | $0.7995 | $0.1946 |

## Prices

USD per million tokens, from `evals/config.py`.

| Model | Input | Cache read | Cache write | Output |
|---|---|---|---|---|
| `claude-sonnet-5-5` | $2 | $0.1 | $2.5 | $10 |
