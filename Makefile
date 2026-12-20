# GNU make targets. Recipes are single commands with no shell syntax, so they run the same under
# sh and under cmd.exe (GNU make on Windows).

COMPOSE ?= docker compose
# The evals' own database on the compose Postgres: dropped and rebuilt every run. Never `course`.
EVAL_DATABASE_URL = postgresql+psycopg://course:course@postgres:5432/course_assistant_eval

# An optional note heading the tool-call summary: make evals EVAL_LABEL="Baseline for #61"
EVAL_LABEL ?=

.PHONY: evals evals-report

# The evals, in the worker image. Real Anthropic calls (ANTHROPIC_API_KEY from .env): a few cents.
# evals/ is mounted so results land in evals/results (committed) and private/results (gitignored).
# The tool-call eval rebuilds the eval database; the extraction evals then add their ingestion
# runs to it, and skip (successfully) when the private labels or syllabi are absent. The syllabus Q&A
# eval (Voyage embeddings too) skips the same way, or without a VOYAGE_API_KEY. The latency and
# cost table runs last: no API calls, it prices the agent and ingestion runs the others left there.
evals:
	$(COMPOSE) build worker
	$(COMPOSE) up -d --wait postgres
	$(COMPOSE) run --rm --no-deps -e DATABASE_URL=$(EVAL_DATABASE_URL) -v "$(CURDIR)/evals:/srv/evals" -v "$(CURDIR)/private:/srv/private" worker python -m evals.tool_calls --split dev "--label=$(EVAL_LABEL)"
	$(COMPOSE) run --rm --no-deps -e DATABASE_URL=$(EVAL_DATABASE_URL) -v "$(CURDIR)/evals:/srv/evals" -v "$(CURDIR)/private:/srv/private" worker python -m evals.extraction --split dev
	$(COMPOSE) run --rm --no-deps -e DATABASE_URL=$(EVAL_DATABASE_URL) -v "$(CURDIR)/evals:/srv/evals" -v "$(CURDIR)/private:/srv/private" worker python -m evals.qa --split dev
	$(COMPOSE) run --rm --no-deps -e DATABASE_URL=$(EVAL_DATABASE_URL) -v "$(CURDIR)/evals:/srv/evals" -v "$(CURDIR)/private:/srv/private" worker python -m evals.latency_cost

# Report runs: the Test Set at production temperature and full k (tool calls k=5, extraction k=3,
# each runner's REPORT_K), for published numbers. Real Anthropic calls, a few dollars. First the
# preflight (building the worker image) estimates the whole report against the cost cap in
# evals/config.py and checks the Test Set is whole (locked, every private label and PDF there),
# touching neither the database nor the API: over the cap or incomplete, make stops there. Each
# run then states its cost in its summary. A missing label file or PDF fails the extraction run
# too, never a skip. Set EVAL_COMPARE=YYYY-MM-DD to compare against an earlier Test Set report.
# EVAL_SPLIT=dev verifies the same report on private Dev Set files. No #61 comparisons.
EVAL_SPLIT ?= test
evals-report:
	$(COMPOSE) run --build --rm --no-deps -e "EVAL_SPLIT=$(EVAL_SPLIT)" -e "EVAL_COMPARE=$(EVAL_COMPARE)" -v "$(CURDIR)/evals:/srv/evals" -v "$(CURDIR)/private:/srv/private" worker python -m evals.report_preflight
	$(COMPOSE) up -d --wait postgres
	$(COMPOSE) run --rm --no-deps -e "EVAL_SPLIT=$(EVAL_SPLIT)" -e "EVAL_COMPARE=$(EVAL_COMPARE)" -e "EVAL_LABEL=$(EVAL_LABEL)" -e DATABASE_URL=$(EVAL_DATABASE_URL) -v "$(CURDIR)/evals:/srv/evals" -v "$(CURDIR)/private:/srv/private" worker python -m evals.report

# Dev Set only, k=3. Both production controls and all ablations share one cost cap.
.PHONY: evals-ablations
evals-ablations: EVAL_SPLIT = dev
evals-ablations:
	$(COMPOSE) up -d --wait postgres
	$(COMPOSE) run --build --rm --no-deps -e "EVAL_SPLIT=$(EVAL_SPLIT)" -e DATABASE_URL=$(EVAL_DATABASE_URL) -v "$(CURDIR)/evals:/srv/evals" -v "$(CURDIR)/private:/srv/private" worker python -m evals.ablations
