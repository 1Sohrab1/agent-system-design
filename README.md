# Persian Digital Design Tutor

A Python project intended to become a Persian educational assistant for
Digital System Design. The planned system will answer questions using
PDF-based retrieval-augmented generation (RAG), retrieve relevant source
passages, and provide evidence-grounded answers.

## Current status

Phase 01 is complete. Phase 02 (PDF ingestion) is in progress: a typed
single-page extraction module, controlled multi-page extraction, JSONL
persistence, a deterministic text-cleaning layer, a structure-aware text
chunking layer, embedding runtime configuration and an OpenRouter embedding
provider, and OpenRouter model catalog and selection support are implemented.

The repository currently provides:

- A `src`-layout Python package.
- Centralized Pydantic settings for OpenRouter connection configuration.
- A single-page PDF extraction module built on PyMuPDF.
- Controlled multi-page extraction with page ranges, explicit page lists,
  failure isolation, and resumable JSONL output.
- A conservative text-cleaning layer with ligature and Persian character
  normalization, repeated-footer detection, and warning reporting.
- A deterministic, structure-aware chunking layer with character limits,
  bounded prose overlap, running-header exclusion, and exact source
  provenance.
- An OpenRouter model catalog client for separate chat and embedding catalogs,
  with verified pricing-based free filtering.
- A CLI for listing, searching, and selecting chat and embedding models, with
  selections persisted locally.
- An OpenRouter embedding provider with batched, strictly validated requests,
  bounded retries, and injectable HTTPS transport.
- Tests for configuration, extraction, cleaning, chunking, embeddings, catalog,
  selection, and CLI behavior.
- Development tooling configuration.

Embedding persistence, vector storage, retrieval, RAG, agent loops, chat
completion, API endpoints, and a non-CLI UI are **not implemented yet**.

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
| `STUDY_AGENT_DATA_DIR` | Data root directory | Default | `data` |

Default values are applied automatically when the variable is absent. Model
IDs are **not** environment variables; select them through the CLI. The API
key is optional at configuration load time; it is only required by features
that actually call OpenRouter.

## Model catalog and CLI

All model access uses OpenRouter; Ollama and local model execution are not
used. The CLI separates the chat catalog (`GET /api/v1/models`) from the
embedding catalog (`GET /api/v1/embeddings/models`). Catalog requests are only
made when a user runs a listing or selection command.

```bash
uv run study-agent models                            # interactive menu
uv run study-agent models list-chat
uv run study-agent models list-embeddings --search openai
uv run study-agent models list-chat --free-only
uv run study-agent models select-chat
uv run study-agent models select-embedding
uv run study-agent models current
```

`--search` filters by model id, name, or provider. `--free-only` uses reported
pricing only: a model is considered free only when all provided base pricing
components are zero and the required pricing fields are present. Missing
pricing is shown as unknown, base charges such as request or reasoning prevent
free classification, and conditional `pricing.overrides` arrays are validated
separately and shown as conditional when they can add charges. Explicit
`:free` variants are labeled, but pricing metadata still governs classification.
Malformed individual catalog entries are skipped and reported as sanitized
warnings rather than corrupting the catalog. HTTP 403 responses are reported as
access denied without retrying or exposing response bodies, headers, or keys.

Model selections are stored independently for chat and embedding in
`.study-agent/model_selection.json` (ignored by Git; override with
`--selection-file PATH` before the `models` subcommand). The file never stores
API keys. Changing the embedding model marks the selection as changed so a
future embedding index can detect that it must be rebuilt.

## Embedding provider

`OpenRouterEmbeddingProvider` sends batched input to `POST /api/v1/embeddings`
using `OPENROUTER_API_KEY` and `OPENROUTER_BASE_URL` from `Settings`. Create it
with `OpenRouterEmbeddingProvider.from_selection(...)` to resolve the persisted
embedding model id, or pass an explicit `model_id`. Requests validate batch and
character limits, restore response order by index, reject malformed or
incomplete responses, retry only transient failures with bounded backoff, and
never expose credentials or raw provider error bodies.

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
│   ├── __main__.py
│   ├── catalog/
│   │   ├── __init__.py
│   │   ├── client.py
│   │   ├── errors.py
│   │   └── models.py
│   ├── cli/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   └── model_commands.py
│   ├── config/
│   │   ├── __init__.py
│   │   ├── model_selection.py
│   │   └── settings.py
│   ├── embeddings/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── errors.py
│   │   ├── models.py
│   │   ├── provider.py
│   │   └── transport.py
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
