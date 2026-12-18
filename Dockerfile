# Public-demo image: synthetic sample letters only, no pasted text, no API keys.
#   docker build -t denialpath .
#   docker run --rm -p 8000:8000 denialpath     then open http://127.0.0.1:8000
FROM python:3.13-slim AS build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
# The pgvector extra lets the same image read its corpus from Postgres (see docker-compose.yml).
RUN pip install --no-cache-dir --prefix=/install ".[pgvector]"

FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DENIALPATH_SAMPLES_ONLY=1 \
    DENIALPATH_SAMPLES_DIR=/app/samples \
    DENIALPATH_EXTRACTOR=rules \
    DENIALPATH_TRUST_PROXY=1 \
    PORT=8000
COPY --from=build /install /usr/local
# Only the synthetic development letters ship, as the demo's samples.
COPY data/letters/dev.jsonl /app/samples/dev.jsonl
RUN useradd --system --uid 10001 --home /app app && chown -R app /app
USER app
WORKDIR /app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import os,urllib.request;urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz',timeout=2)"
CMD ["sh", "-c", "exec uvicorn denialpath.web.app:app --host 0.0.0.0 --port ${PORT} --proxy-headers --no-server-header"]
