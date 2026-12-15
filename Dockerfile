FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LEARNPATH_PROJECT_ROOT=/app

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN python -m pip install --no-cache-dir .

COPY simulator/ ./simulator/
COPY static/ ./static/

RUN useradd --create-home --shell /usr/sbin/nologin learnpath \
    && mkdir -p /app/data/state \
    && chown -R learnpath:learnpath /app

USER learnpath

EXPOSE 8000

CMD ["uvicorn", "learnpath.api:app", "--host", "0.0.0.0", "--port", "8000"]
