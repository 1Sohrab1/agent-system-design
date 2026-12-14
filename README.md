# Persian Digital Design Tutor

A Python project intended to become a Persian educational assistant for
Digital System Design. The planned system will answer questions using
PDF-based retrieval-augmented generation (RAG), retrieve relevant source
passages, and provide evidence-grounded answers.

## Current status

Phase 01 is complete. Phase 02 (PDF ingestion) is in progress: a typed
single-page extraction module, controlled multi-page extraction, JSONL
persistence, a deterministic text-cleaning layer, and a structure-aware text
chunking layer are implemented.

The repository currently provides:

- A `src`-layout Python package.
- Centralized Pydantic settings for OpenRouter and Ollama.
- A single-page PDF extraction module built on PyMuPDF.
- Controlled multi-page extraction with page ranges, explicit page lists,
  failure isolation, and resumable JSONL output.
- A conservative text-cleaning layer with ligature and Persian character
  normalization, repeated-footer detection, and warning reporting.
- A deterministic, structure-aware chunking layer with character limits,
  bounded prose overlap, running-header exclusion, and exact source
  provenance.
- Tests for configuration, extraction, cleaning, and chunking behavior.
- Development tooling configuration.

Embeddings, vector storage, retrieval, RAG, agent loops, LLM providers, API
endpoints, and UI are **not implemented yet**.

## Technology stack

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) for dependency and environment management
- Pydantic Settings for configuration
- python-dotenv for `.env` support
- pytest, Ruff, and mypy for testing and quality checks

## Installation

```bash
uv sync
```

This creates a virtual environment and installs the runtime and development
dependencies declared in `pyproject.toml`.

## Environment configuration

Create a local environment file from the template:

```bash
cp .env.example .env
```

Edit `.env` with local values. Do not commit `.env` or real credentials.

Supported variables:

| Variable | Purpose | Kind | Value |
|---|---|---|---|
| `OPENROUTER_API_KEY` | OpenRouter API key | Optional | No default; unset until configured |
| `OPENROUTER_BASE_URL` | OpenRouter API base URL | Default | `https://openrouter.ai/api/v1` |
| `OPENROUTER_EMBEDDING_MODEL` | OpenRouter embedding model | Optional | No default model selected; unset until configured |
| `OLLAMA_BASE_URL` | Ollama server URL | Default | `http://localhost:11434` |
| `OLLAMA_MODEL` | Ollama generation model | Optional | No default model selected; unset until configured |
| `STUDY_AGENT_DATA_DIR` | Data root directory | Default | `data` |

Default values are applied automatically when the variable is absent. Optional
values have no default and remain unset; configure them explicitly after
selecting the required credentials or models.

The API key is optional at configuration load time; it is only required by
features that actually call OpenRouter.

## Tests and quality checks

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy --strict src
uv run pytest -q
```

## Project structure

```text
.
├── src/study_agent/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py
│   ├── cleaning/
│   │   ├── __init__.py
│   │   ├── errors.py
│   │   ├── furniture.py
│   │   ├── models.py
│   │   ├── normalize.py
│   │   └── pipeline.py
│   ├── chunking/
│   │   ├── __init__.py
│   │   ├── errors.py
│   │   ├── models.py
│   │   ├── pipeline.py
│   │   ├── splitter.py
│   │   └── structure.py
│   └── extraction/
│       ├── __init__.py
│       ├── errors.py
│       ├── images.py
│       ├── models.py
│       ├── multipage.py
│       ├── page.py
│       ├── text.py
│       └── vectors.py
├── tests/
├── data/
│   ├── raw/
│   ├── processed/
│   └── indexes/
├── docs/
├── scripts/
├── pyproject.toml
├── .env.example
└── AGENTS.md
```

Generated data under `data/` is ignored by Git while the directory structure is
kept.
