FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Dependency layer first: cached until pyproject.toml/uv.lock change.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Application code (no secrets, no PDF — both are mounted/ injected at runtime).
COPY app.py ./
COPY assistant/ ./assistant/
COPY .streamlit/ ./

RUN useradd --create-home --uid 10001 appuser
USER appuser

# Documentation only; the real port comes from STREAMLIT_SERVER_PORT.
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD /app/.venv/bin/python -c 'import os, urllib.request as u; u.urlopen("http://127.0.0.1:" + os.environ.get("STREAMLIT_SERVER_PORT", "8501") + "/_stcore/health")'

CMD ["/app/.venv/bin/streamlit", "run", "app.py"]
