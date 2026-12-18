FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

# Install only the dependencies declared in pyproject.toml, before copying code, so code-only
# changes reuse this layer. The app itself runs from /srv/app and is not pip-installed.
COPY pyproject.toml ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']))" > requirements.txt \
    && pip install -r requirements.txt

COPY app ./app
COPY alembic.ini ./alembic.ini
COPY migrations ./migrations
# The evals run in this image too (`make evals`).
COPY evals ./evals

RUN useradd --system --uid 10001 --no-create-home appuser
USER appuser

EXPOSE 8000

# The same image runs api and worker (arq app.worker.WorkerSettings) with different commands.
# --no-access-log: request URLs carry OAuth codes and link tokens; we log one structured line per
# webhook request ourselves.
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
