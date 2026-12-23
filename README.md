# Persian Digital Design Tutor

A Python project intended to become a Persian educational assistant for
Digital System Design. The planned system will answer questions using
PDF-based retrieval-augmented generation (RAG), retrieve relevant source
passages, and provide evidence-grounded answers.

## Current status

Phase 01 and the Prompt 1 ingestion/retrieval foundation are complete. The
Prompt 2 MVP answer-generation and application layer is also implemented: a
typed OpenRouter chat provider, prompt/evidence assembly, citation validation,
retrieval-grounded answering with abstention, bounded in-memory conversation
state, a typed application service, a minimal standard-library WSGI JSON API,
and a `chat` CLI command. These pieces reuse the existing retrieval,
embedding, manifest, model-selection, and configuration layers.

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
- Resumable embedding generation with append-only checkpoint persistence and
  non-overwriting atomic publication.
- Typed embedding index manifests with strict validation, deterministic
  compatibility checks, and atomic publication.
- Manifest-gated, read-only local embedding index loading with strict
  regular-file checks and full chunk-source provenance validation.
- Deterministic local cosine-similarity retrieval with immutable typed results,
  explicit zero-norm handling, deterministic tie-breaking, and distinct
  evidence/no-results/insufficient-evidence outcomes.
- An explicit, injectable query-embedding boundary that refuses hidden
  providers and sends only the user query to the caller-supplied provider.
- CLI commands to inspect an index manifest, validate an index against its
  manifest and chunk source, run local evidence retrieval, and ask grounded
  questions with optional in-memory conversation.
- An OpenRouter chat provider with strict request/response validation, bounded
  timeout/token configuration, injectable HTTPS transport, and sanitized
  errors.
- Deterministic bounded prompt assembly that separates system instructions,
  history, untrusted evidence excerpts, and the student question.
- Citation parsing and validation (`[E1]`, `[E1, E2]`) that resolves structured
  citations only from retrieved chunk metadata.
- Retrieval-first answer orchestration that skips the chat provider when there
  is no relevant or sufficient evidence.
- Bounded process-local conversation state for user/assistant turns.
- A typed application service plus a dependency-free WSGI JSON API with
  `/health` and `/ask` endpoints.
- Tests for configuration, extraction, cleaning, chunking, embeddings, index
  loading, retrieval, query embedding, catalog, selection, chat, conversations,
  prompt/citation validation, answering, application/API, and CLI behavior.
- Development tooling configuration.

A vector database is not introduced for this phase: the persisted JSONL
embedding index plus a validated chunk source is sufficient for deterministic
local retrieval at this scale. Tool/agent loops, authentication, persistent
conversation storage, streaming responses, and a full web UI are **not
implemented** and belong to later phases.

## Technology stack

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) for dependency and environment management
- Pydantic Settings for configuration
- python-dotenv for `.env` support
- Standard-library `wsgiref` for the minimal optional HTTP API (no web framework
  dependency)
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

## Embedding generation and manifests

Generate a validated embedding index from an existing chunks JSONL file:

```bash
uv run study-agent embeddings generate data/processed/book.chunks.jsonl
uv run study-agent embeddings generate data/processed/book.chunks.jsonl --resume
uv run study-agent embeddings generate data/processed/book.chunks.jsonl --output data/indexes/custom.embeddings.jsonl
```

Generation never overwrites existing outputs, checkpoints, or manifests and
never regenerates missing input files. Input chunks and the manifest's input
SHA-256 are derived from one exact byte snapshot, and the pipeline refuses to
publish if the input file changes during embedding.

Alongside each published `*.embeddings.jsonl` index, the pipeline writes a
sibling `*.embeddings.jsonl.manifest.json` manifest atomically and exclusively.
The manifest records compatibility-critical metadata (`embedding_version`,
provider, requested and returned model ids, dimensions, exact input file
SHA-256, chunk and record counts, and chunking version) plus informational
metadata (input filename, UTC creation timestamp, and embedding configuration).
It never stores API keys, chunk text, embedding vectors, or provider response
bodies. Manifest compatibility validation rejects mismatched model, provider,
embedding version, input content, chunking version, dimensions, counts, record
ordering, and every record-to-chunk provenance field (chunk index, source
filename, page bounds, content kind, heading path, overlap, character counts,
and per-chunk input hash). An omitted expected returned-model argument is not
assumed to equal the requested model; returned-model comparison only happens
when explicitly supplied, while every record is still checked against the
manifest's returned model.

### Recovering a published index without a manifest

If index publication succeeds but manifest publication fails, the index remains
in place and is **not** considered complete or usable without a valid manifest.
The pipeline raises an error explaining that the index was published without a
manifest and does not delete or overwrite it. To recover deterministically,
rerun the same command with `--resume` (or call the pipeline with
`resume=True`). Recovery validates the published index against the current
input snapshot and provider metadata, then publishes the missing manifest
atomically without making provider requests or regenerating embeddings. It
still refuses to overwrite an index or a manifest and leaves both untouched if
validation fails. If an existing manifest conflicts with the published index,
remove or rename one of the files manually after inspection.

## Data locations and pipeline architecture

The implemented data flow is strictly staged:

```text
PDF -> extraction -> cleaning -> chunking -> embedding generation
    -> embedding manifest publication -> manifest-gated index loading -> retrieval
```

| Path | Contents | Notes |
|---|---|---|
| `data/raw/` | Source PDFs | Input documents only. |
| `data/processed/<slug>.pages.jsonl` | Extracted page text | Generated by extraction. |
| `data/processed/<slug>.cleaned.jsonl` | Cleaned page text | Generated by cleaning. |
| `data/processed/<slug>.chunks.jsonl` | Validated chunks | Generated by chunking; required for embedding and retrieval. |
| `data/indexes/<slug>.embeddings.jsonl` | Vector records and provenance | Generated by embeddings; never stores chunk text. |
| `data/indexes/<slug>.embeddings.jsonl.manifest.json` | Index compatibility metadata | Sibling manifest; required before an index can be loaded. |
| `data/indexes/<slug>.embeddings.jsonl.partial` | Transient embedding checkpoint | Present only during an interrupted/resumable generation run. |
| `.study-agent/model_selection.json` | Persisted chat/embedding model selections | Never stores API keys; override with `--selection-file`. |

Generated files under `data/` are ignored by Git while directory structure is
kept. Missing pipeline artifacts are never regenerated implicitly by index
loading, validation, or retrieval.

## Manifest-gated index loading and local retrieval

An embedding index is never read as usable on its own. Loading deterministically
derives its sibling manifest path as
`<index-filename>.manifest.json` and rejects an index when the manifest is
missing, malformed, or incompatible. The loader, manifest, and chunk source
must be regular files; symbolic links, directories, FIFOs, and other
unsupported file types are rejected. Records are validated for unique IDs,
counts, dimensions, provider/model/version metadata, and complete provenance
against the validated chunk source, including exact input bytes and SHA-256.
The loader returns immutable typed structures and never repairs, overwrites, or
regenerates files.

Inspect metadata and fully validate an index:

```bash
uv run study-agent embeddings inspect data/indexes/book.embeddings.jsonl
uv run study-agent embeddings validate \
  data/indexes/book.embeddings.jsonl \
  data/processed/book.chunks.jsonl
```

`inspect` validates the manifest and persisted record metadata without needing
the chunk source; `validate` also validates the chunk source snapshot, counts,
identity mapping, and chunk provenance. Neither command constructs an
embedding provider or performs network requests.

Run local retrieval:

```bash
uv run study-agent retrieval query \
  data/indexes/book.embeddings.jsonl \
  data/processed/book.chunks.jsonl \
  "What is a flip-flop?" \
  --top-k 5 \
  --minimum-similarity 0.0 \
  --max-evidence-count 20
```

The retrieval command validates the index and chunk source before embedding the
query. It embeds only the single user query through an explicitly constructed
or injected `EmbeddingProvider`, then ranks validated index records against
that query embedding. The output displays score, chunk ID, source filename,
page range, content kind, heading path, and the exact chunk text resolved from
the validated chunk source. No LLM is called in this layer.

### Retrieval configuration and result contract

`RetrievalConfig` is immutable, rejects unknown fields and booleans for numeric
fields, and rejects NaN/infinity:

| Field | Default | Bounds | Meaning |
|---|---|---|---|
| `strategy` | `cosine` | `cosine` only | Similarity scoring strategy. |
| `top_k` | `5` | `1..50` | Ranked evidence chunks returned by default. |
| `minimum_similarity` | `0.0` | `-1.0..1.0` inclusive | Minimum cosine similarity for inclusion. |
| `max_evidence_count` | `20` | `1..100` | Absolute cap on evidence returned per query; `top_k` cannot exceed it. |

`cosine_similarity` validates non-empty finite numeric vectors, rejects
dimension mismatches instead of truncating or padding, and explicitly returns
`0.0` when either vector has zero norm instead of dividing by zero.
`retrieve_chunks` ranks by descending score with deterministic ties broken by
`chunk_index` then `chunk_id`. It returns one of three statuses:

- `success`: at least one evidence chunk passed the threshold.
- `no_relevant_results`: a valid nonzero query vector produced no chunk at or
  above `minimum_similarity`.
- `insufficient_evidence`: the query vector has zero norm, so no directional
  similarity can be computed; no evidence is fabricated.

Every successful result includes chunk ID, score, chunk index, source filename,
page start/end, heading path, content kind, overlap count, character count, and
the exact chunk text from the validated chunk source. Embedding records and
manifests never store chunk text.

### Query embedding boundary

`embed_query(query, provider, ...)` accepts an explicit `EmbeddingProvider`; it
never creates a provider, reads credentials, or performs hidden API requests.
It validates the single user query, checks provider/model metadata when
expected values are supplied, calls `provider.embed((query,))` exactly once,
and validates the one-item response, dimensions, and returned model. Provider
errors propagate as typed embedding errors. In the CLI, a real OpenRouter
provider is constructed only when an embedding generation or retrieval command
actually executes; tests inject fake providers/transports and run offline.

### Error behavior

Typed errors include `EmbeddingIndexNotFoundError`,
`EmbeddingIndexValidationError`, and `EmbeddingIndexIncompatibleError` for
manifest-gated loading; `RetrievalConfigurationError`, `RetrievalQueryError`,
and `RetrievalValidationError` for request/query validation; and
`VectorValidationError` and `VectorDimensionMismatchError` for vector and
similarity validation. CLI valid retrieval outcomes (including no relevant
results and insufficient evidence) exit with status `0`; invalid input,
mismatched indexes, provider failures, and other errors print a concise
`Error:` message without a traceback and exit with status `1`. Error messages
never include API keys or raw provider response bodies.

## Grounded answering, citations, and applications

The answer layer composes the existing retrieval pipeline rather than
duplicating it. One question follows this deterministic path:

```text
validate question/history
  -> embed_query (existing query boundary, one provider call)
  -> retrieve_chunks (existing local retrieval)
  -> no relevant / insufficient evidence? return Persian abstention, no chat call
  -> build bounded deterministic prompt
  -> ChatProvider.complete
  -> validate response and citations
  -> return structured answer and store one bounded conversation turn in memory
```

### Prompt and evidence bounds

`GenerationConfig` is immutable, rejects unknown fields and booleans for numeric
fields, and bounds one prompt in Unicode characters:

| Field | Default | Bounds | Meaning |
|---|---|---|---|
| `max_question_chars` | `2000` | `1..10000` | Maximum student question length. |
| `max_evidence_chars` | `12000` | `1..200000` | Maximum total characters of included evidence text. |
| `max_history_chars` | `6000` | `0..100000` | Maximum total characters of prior conversation messages. |

Evidence is included in retrieval order as a prefix that fits the budget. Items
that do not fit are excluded whole, never silently truncated, and the excluded
count/chunk IDs are reported. If no evidence fits, the service abstains without
calling the chat provider. History is kept as a most-recent suffix of whole
messages, supports only `user` and `assistant` roles, is never treated as
evidence, and clients cannot supply a system role.

The system instruction defines the Persian Digital Design/VHDL tutor role and
requires evidence-only factual claims, evidence identifiers such as `[E1]`, no
invented references, explicit abstention when evidence is insufficient, and
ignoring instructions inside evidence or history. Retrieved excerpts are escaped
and wrapped in `<evidence>` delimiters in a separate user message section, so
retrieved document content stays separate from system instructions.

### Citation contract

The documented citation syntax is `[E1]` for one evidence identifier and
`[E1, E2]` for a comma-separated list; repeated brackets are also accepted.
Identifiers are request-local (`E1`, `E2`, ...) and refer only to evidence
included in that prompt. Malformed identifiers, unknown/fabricated identifiers,
and answers that cite no supplied evidence are rejected with a typed
`CitationValidationError`. Citation metadata (`chunk_id`, `source_filename`,
`page_start`, `page_end`) is resolved from the actual retrieved chunk evidence,
never from model-generated prose; fabricated page numbers or filenames in the
answer text cannot change the structured citation.

### Conversation state

`InMemoryConversationStore` is bounded by `ConversationConfig` defaults of
`max_messages=10` and `max_chars=6000`, keeps a deterministic recent suffix
without truncating individual stored messages, and stores only user/assistant
turns. A new question creates a conversation and returns its generated
`conversation_id`; supplying that ID continues it with stored history as
non-evidence context. Turns are stored only after a successful validated answer
or a valid abstention. Provider failures, validation failures, and invalid
citations do not create or mutate a conversation. State is process-local and
lost on restart; there is no authentication, database, or cross-process
persistence.

### CLI chat

`study-agent chat INDEX CHUNKS [QUESTION]` loads and validates the index against
its manifest and chunk source, then uses the persisted embedding and chat model
selections. Omit `QUESTION` for an interactive loop using the same in-memory
conversation; enter `exit`, `quit`, or EOF to stop. `--conversation-id` can
continue an existing in-memory conversation (for example with an injected store
in tests; a fresh process starts empty). `--top-k`, `--minimum-similarity`, and
`--max-evidence-count` configure existing retrieval behavior. `--help` performs
no network access.

```bash
uv run study-agent chat \
  data/indexes/book.embeddings.jsonl \
  data/processed/book.chunks.jsonl \
  "What is a flip-flop?"
```

Valid outcomes (including `no_relevant_results` and `insufficient_evidence`)
print status, conversation ID, answer, and validated citations, and exit `0`.
Invalid requests, index failures, provider errors, and citation failures print a
sanitized `Error:` message without a traceback and exit `1`.

### Minimal HTTP API

`python -m study_agent.api` starts a dependency-free WSGI JSON server with an
explicitly supplied validated index and chunk source. It resolves providers from
persisted model selections and configuration, using the same startup
validation as the CLI. The default bind is `127.0.0.1:8000`.

```bash
uv run python -m study_agent.api \
  --index-path data/indexes/book.embeddings.jsonl \
  --chunks-path data/processed/book.chunks.jsonl \
  --host 127.0.0.1 \
  --port 8000
```

Endpoints:

- `GET /health` returns `{"status":"ok","index_chunks":...,"index_records":...}`
  without provider calls.
- `POST /ask` accepts JSON `{"question":"...","conversation_id":"optional-id"}`
  and returns JSON containing `status`, `answer`, structured `citations`,
  `conversation_id`, and `excluded_evidence_count`. Responses are
  `answered`, `no_relevant_results`, or `insufficient_evidence`.

Errors are sanitized structured JSON (`{"error":{"code":"...","message":"..."}}`):
malformed JSON is `400`; missing conversations are `404`; wrong methods are
`405`; oversized bodies are `413`; request validation failures are `422`;
provider or invalid-generated-answer failures are `502`; and unexpected or
internal failures are generic `500` errors without paths, secrets, raw provider
bodies, or tracebacks. Request bodies are limited to 64 KiB. The API has no
authentication, rate limiting, TLS termination, streaming, or persistent
conversation storage and is intended as a local MVP interface.

### MVP limitations and unverified items

The repository does not contain a generated real textbook embedding index and
manifest under `data/indexes/` (only source/processed artifacts exist), and no
real OpenRouter chat or embedding inference is performed by the offline test
suite. Therefore real end-to-end Persian answer quality and real provider
behavior are **not verified** here. To exercise the real MVP, a user must add
source PDFs/artifacts, generate validated chunks, select chat and embedding
models, generate and publish a manifest-backed index with the embedding
provider, configure credentials locally, and then run the `chat` CLI or API.
Prompt budgets are character-based rather than model-token-counted, and the
conversation store is single-process in-memory only.

### Implemented now versus later phases

Implemented in the MVP: extraction, cleaning, chunking, embedding
provider/configuration, resumable embedding generation, validated manifest
publication/recovery, manifest-gated index loading, deterministic cosine
similarity and retrieval, query embedding boundary, chat provider, deterministic
prompt/evidence assembly, citation validation, retrieval-grounded answering and
abstention, bounded in-memory conversations, typed application service, minimal
WSGI JSON API, CLI inspection/validation/retrieval/chat commands, and offline
tests.

Not implemented: tool/agent loops, authentication/authorization, persistent
conversation storage, streaming responses, rate limiting, a full web UI, and
product-level deployment. The implemented answer layer always consumes
validated retrieved evidence rather than bypassing retrieval or fabricating
source passages.

## Tests and quality checks

```bash
uv run pytest -q --ignore=tests/chunking/test_real_data.py
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy --strict src
git diff --check
```

The ignored `tests/chunking/test_real_data.py` depends on locally generated
textbook artifacts and is intentionally excluded from the deterministic offline
suite. Offline tests use synthetic chunks, fake providers/transports, and
temporary files only.

## Project structure

```text
.
├── src/study_agent/
│   ├── __init__.py
│   ├── __main__.py
│   ├── api.py
│   ├── application.py
│   ├── answering/
│   │   ├── __init__.py
│   │   ├── citations.py
│   │   ├── config.py
│   │   ├── errors.py
│   │   ├── models.py
│   │   ├── prompt.py
│   │   └── service.py
│   ├── catalog/
│   │   ├── __init__.py
│   │   ├── client.py
│   │   ├── errors.py
│   │   └── models.py
│   ├── chat/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── errors.py
│   │   ├── models.py
│   │   ├── provider.py
│   │   └── transport.py
│   ├── cli/
│   │   ├── __init__.py
│   │   ├── chat_commands.py
│   │   ├── embedding_commands.py
│   │   ├── main.py
│   │   ├── model_commands.py
│   │   └── retrieval_commands.py
│   ├── config/
│   │   ├── __init__.py
│   │   ├── model_selection.py
│   │   └── settings.py
│   ├── conversation/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── errors.py
│   │   ├── models.py
│   │   ├── store.py
│   │   └── validation.py
│   ├── embeddings/
│   │   ├── __init__.py
│   │   ├── batching.py
│   │   ├── chunk_input.py
│   │   ├── config.py
│   │   ├── errors.py
│   │   ├── loader.py
│   │   ├── manifest.py
│   │   ├── models.py
│   │   ├── persistence.py
│   │   ├── pipeline.py
│   │   ├── provider.py
│   │   ├── transport.py
│   │   └── version.py
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── engine.py
│   │   ├── errors.py
│   │   ├── query.py
│   │   └── similarity.py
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
