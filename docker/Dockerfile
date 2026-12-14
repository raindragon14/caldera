FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install .

FROM python:3.11-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN groupadd --gid 1000 caldera \
    && useradd --uid 1000 --gid caldera --create-home --shell /usr/sbin/nologin caldera

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app

USER 1000:1000
EXPOSE 8001

CMD ["caldera", "serve", "--host", "0.0.0.0", "--port", "8001"]
