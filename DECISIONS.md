# Decisions

Small calls made while building, where the spec left a detail open. Newest last within each milestone. Architectural decisions that are hard to reverse go in `docs/adr/` instead.

## Milestone 1

### Scaffold (#2)

- **Stdlib logging, no logging library.** A small JSON formatter with key-based redaction covers the need, and the spec's stack lists no logging dependency. Secrets (any key containing `token`, `secret`, `password`, ...) are redacted at every level. Message bodies (`body`, `text`, ...) are redacted at info level and above.
- **`httpx` and `httpcore` loggers capped at WARNING.** Their info lines include full request URLs.
- **uvicorn runs with `--no-access-log`.** Access logs print request URLs, and the OAuth callback and link URLs carry codes and signed tokens. The webhook writes its own structured line instead (ticket 4).
- **App factory, no module-level `app`.** Run with `uvicorn app.main:create_app --factory`. Importing the module needs no configuration, so tests control the environment.
- **Settings read the real environment only (no `.env` loading in code).** docker-compose passes `.env` to the containers. This keeps tests independent of a developer's local `.env`.
- **Required settings have no defaults.** A bad deploy fails at startup naming the missing variable. Optional with defaults: `LOG_LEVEL`, `DEFAULT_TIMEZONE`, and the LLM and embedding variables, which Milestone 1 does not use. `EMBEDDING_DIM` defaults to 1024 as a placeholder until an embedding model is chosen in Milestone 3.
- **`/healthz` is liveness only.** It does not touch Postgres or Redis, so a dependency blip cannot make the host restart a healthy process. Real-service connectivity is covered by the `services`-marked tests.
- **`services` tests skip locally, fail in CI.** They skip when Postgres or Redis is unreachable on a developer machine and fail when `CI=true` (set by GitHub Actions), so a broken service container can never make CI quietly pass.
- **Postgres image is `pgvector/pgvector:pg16`** in compose and CI so the extension is available from Milestone 3 without changing images.
- **Ruff and mypy cover `app/` and `tests/`; `docs/` is excluded** from ruff because the formatter would reformat code blocks in the spec.
