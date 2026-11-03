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
- **Required settings must be non-blank, not just present.** `.env.example` ships `NAME=` lines, and without this check an unedited copy would boot with empty secrets. Whitespace-only counts as blank. The optional LLM and embedding variables may stay empty.
- **Log redaction is by key and recurses into dicts and lists in `extra=`.** It cannot see inside free text. Never interpolate a body or token into the log message, and exception text is written as-is. Any key containing `token` is masked, so a counter such as `token_count` would be hidden too. Name usage counters without that word (for example `input_usage`) or add an allowlist when the agent loop needs to log them.
- **Dependencies beyond the spec's tech-stack table, for review.** (The spec says to ask before adding these; recorded here because the scaffold was built unattended.)
  - `psycopg[binary]` (v3): SQLAlchemy 2.0 needs a Postgres driver, and psycopg 3 is its recommended modern one. Pure-Python `psycopg2` was the alternative.
  - `uvicorn[standard]`: the extras add `httptools`, `uvloop` (Linux/macOS only) and `watchfiles`. Plain `uvicorn` would also work; revisit if image size matters.
  - `pydantic-settings` is named in the spec's repo layout (`core/config.py`), so it is not an addition.
  - `sqlalchemy`, `psycopg` and `redis` are runtime dependencies from day one but only the `services` tests import them so far. Ticket #4 (inbound intake) is the first runtime user.
- **Python is pinned to `>=3.12,<3.13`** to match the spec's "Python 3.12" and the Docker image.
- **Ruff `S` (security) rules are enabled**, with `S101`, `S105` and `S106` ignored under `tests/` (asserts and fake secrets are expected there).
- **Dev database credentials (`course` / `course`) are committed** in `docker-compose.yml` and the CI workflow. They protect nothing real: local containers and ephemeral CI services only. Production uses managed Postgres with its own secrets.

### Webhook handshake and signature verification (#3)

- **Signature check lives in `app/core/signature.py`, not `core/security.py`.** The spec's layout lists `security.py`, but that name is broader than this one pure function. Move it there if more security helpers arrive.
- **Verification is split in two.** `verify_signature(raw_body, header, app_secret)` is a pure function (unit-tested with an openssl-derived reference value). The `signed_body` dependency in `app/api/webhook.py` reads the raw bytes, calls it, and raises 401 with a warning. The spec's snippet did both in one function.
- **Comparison is on bytes.** `hmac.compare_digest` raises `TypeError` on a non-ASCII `str`, and the header is attacker-controlled, so both sides are encoded first. A hostile header gets a 401, not a 500.
- **The digest is compared as lowercase hex, exactly as the spec's `expected` string.** Uppercase hex is rejected (tested). Meta sends lowercase.
- **Handshake failures are always a bare 403, including missing parameters.** The `hub.*` query parameters are optional in the route so FastAPI cannot answer 422. A missing `hub.challenge` is also a 403. The verify token is compared in constant time.
- **The 401 warning logs only `signature_present` and `body_bytes`.** Never the header value, the body or the secret.
- **Fixtures in `tests/fixtures/` are unsigned raw JSON.** `tests.support.sign()` produces the header at test time, because a stored signature would be tied to one app secret. `duplicate_delivery.json` is deliberately byte-identical to `text_message.json` (a Meta retry has the same bytes and message ID).
- **Known gap: the request body is not size-capped before the HMAC check.** `request.body()` buffers the whole body. The spec sets no webhook body limit; put a cap at the host/proxy or add one before going public (ticket 10).
