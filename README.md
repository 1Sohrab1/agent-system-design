# Persian PDF AI Assistant

A minimal AI chatbot that answers specialized questions **in Persian (Farsi)** based on one fixed,
digitally readable PDF. Built on the OpenRouter chat/completions API, with a Streamlit
chat UI.

## Architecture

Deliberately simple — no agent frameworks, no RAG, no vector stores, no separate backend:

- `app.py` — Streamlit entry point: session state, chat flow, cached PDF text extraction, error states.
- `assistant/` — small, fully typed modules:
  - `config.py` — Pydantic settings from environment variables / `.env`
  - `prompts.py` — strict system prompt, kept separate from application logic
  - `document.py` — PDF validation and text extraction
  - `openrouter.py` — client creation, bounded history, request assembly, model calls
  - `errors.py` — typed errors with Persian, user-safe messages
  - `ui.py` + `style.css` — header/identity, RTL layout, and Ghostty theme styling
- `.streamlit/config.toml` — Streamlit base theme colors (Ghostty palette)
- `data/document.pdf` — the fixed source document (gitignored; mounted read-only in Docker)

Runtime flow:

1. On first run the PDF is validated and its text is extracted **once**, then cached with
   `st.cache_resource` and reused for every subsequent question.
2. Each question sends: the document text + bounded conversation history (last 12 messages) +
   the new question, with the strict prompt as the system message.
3. Conversation history lives in `st.session_state`, bounded to keep token usage in check.

## Prerequisites

- Python 3.13+ and [uv](https://docs.astral.sh/uv/)
- An OpenRouter API key (<https://openrouter.ai/keys>)
- Docker + Docker Compose (only for containerized execution)

## Environment configuration

```bash
cp .env.example .env
# edit .env and set OPENROUTER_API_KEY to your real key
```

| Variable                   | Default             | Purpose                                    |
| -------------------------- | ------------------- | ------------------------------------------ |
| `OPENROUTER_API_KEY`       | — (required)        | OpenRouter API key                         |
| `OPENROUTER_MODEL`         | `openrouter/auto`   | OpenRouter model ID                        |
| `OPENROUTER_BASE_URL`      | `https://openrouter.ai/api/v1` | OpenRouter API base URL          |
| `PDF_PATH`                 | `data/document.pdf` | Path to the fixed source PDF               |
| `STREAMLIT_SERVER_PORT`    | `8501`              | Port for local run and Docker host/container |

`.env` is gitignored — never commit real credentials.

## PDF placement

Put the fixed source document at `data/document.pdf` (or point `PDF_PATH` elsewhere). The `data/`
directory is gitignored except for `.gitkeep`; the PDF itself is never tracked. The app fails
gracefully with a clear Persian error if the file is missing, empty, or not a valid PDF.

## Local installation and execution (uv)

```bash
uv sync                             # reproducible install from uv.lock (runtime + dev tools)
uv run --env-file .env streamlit run app.py
```

Then open <http://localhost:8501>. `--env-file` exports every variable, including
`STREAMLIT_SERVER_PORT`, which Streamlit reads natively.

## Docker execution

```bash
cp .env.example .env                # set OPENROUTER_API_KEY
docker compose up --build
```

Notes:

- `data/` is mounted **read-only**; neither the PDF nor any secret is baked into the image.
- The container runs as a non-root user and carries a health check against `/_stcore/health`.
- `STREAMLIT_SERVER_PORT` is used for both the host and the container port, so they never drift.

## Development

```bash
uv sync                             # includes the dev group (ruff, mypy, pytest)
uv run ruff format app.py assistant tests/assistant
uv run ruff check app.py assistant tests/assistant
uv run mypy                         # strict mode, configured in pyproject.toml
uv run pytest                       # unit tests (tests/assistant)
```

## Troubleshooting

| Symptom                                          | Cause / fix                                                  |
| ------------------------------------------------ | ------------------------------------------------------------ |
| «پیکربندی نامعتبر است…»                          | `OPENROUTER_API_KEY` missing or blank — create `.env` from `.env.example` |
| «فایل سند یافت نشد…»                            | PDF not at `data/document.pdf` (or wrong `PDF_PATH`)         |
| «فایل سند یک PDF معتبر نیست…»                   | The file lacks a `%PDF-` header                              |
| OpenRouter error 404                            | `OPENROUTER_MODEL` is not a supported model ID               |
| OpenRouter error 429                             | Rate limit — wait and retry                                  |
| `address already in use`                         | Change `STREAMLIT_SERVER_PORT` in `.env`                     |
| Persian text renders with boxes in the browser    | Install a Persian font on the host (e.g. Vazirmatn, Tahoma)  |
