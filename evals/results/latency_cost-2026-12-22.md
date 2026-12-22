# Latency and cost, 2026-12-22

From the `agent_runs` rows of this run's evals: agent runs from the tool-call eval, ingestion runs from the extraction evals. Per message: an agent message is one run; a Syllabus's ingestion is its LLM calls (detection, then extraction) summed. Tokens are every input token read, cached or not, plus output. p95 is the nearest rank. Only runs of `claude-sonnet-5-5`.

| Metric | Agent | Ingestion |
|---|---|---|
| Messages | 830 | 30 |
| Latency median | 2.8 s | 16.6 s |
| Latency p95 | 5.2 s | 25.8 s |
| Tokens per message, median | 26,410 | 19,111 |
| Tokens per message, p95 | 40,244 | 23,003 |
| Dollars per message, median | $0.0057 | $0.0562 |
| Dollars per message, p95 | $0.0106 | $0.0796 |
| Dollars per message, mean | $0.0062 | $0.0554 |
| Dollars, total | $5.1780 | $1.6608 |

## Prices

USD per million tokens, from `evals/config.py`.

| Model | Input | Cache read | Cache write | Output |
|---|---|---|---|---|
| `claude-sonnet-5-5` | $2 | $0.1 | $2.5 | $10 |
