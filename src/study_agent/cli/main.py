"""Argument parsing and entry point for the study-agent CLI."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from study_agent.answering import AnsweringError
from study_agent.application import StudyAgentApplication
from study_agent.catalog import (
    HttpTransport,
    ModelCatalogConfigurationError,
    ModelCatalogError,
    ModelSelectionError,
    OpenRouterModelCatalogClient,
)
from study_agent.chat import ChatError, ChatHttpTransport, ChatProvider, OpenRouterChatProvider
from study_agent.cli.chat_commands import ChatCommands
from study_agent.cli.embedding_commands import EmbeddingCommands
from study_agent.cli.model_commands import (
    KIND_CHAT,
    KIND_EMBEDDING,
    ModelCommands,
)
from study_agent.cli.retrieval_commands import RetrievalCommands, build_retrieval_config
from study_agent.config.model_selection import (
    DEFAULT_MODEL_SELECTION_PATH,
    ModelSelectionStore,
)
from study_agent.config.settings import Settings, get_settings
from study_agent.conversation import (
    ConversationError,
    ConversationStore,
)
from study_agent.embeddings import (
    EmbeddingError,
    EmbeddingHttpTransport,
    EmbeddingProvider,
    OpenRouterEmbeddingProvider,
    load_embedding_index,
)
from study_agent.retrieval import RetrievalError


def _add_filter_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--search",
        default=None,
        help="Filter models by id, name, or provider (case-insensitive).",
    )
    parser.add_argument(
        "--free-only",
        action="store_true",
        help="Only show models whose pricing metadata proves they are free.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="study-agent",
        description="Discover, inspect, and select OpenRouter models.",
    )
    parser.add_argument(
        "--selection-file",
        type=Path,
        default=DEFAULT_MODEL_SELECTION_PATH,
        help="Local JSON file for persisted model selections.",
    )
    subparsers = parser.add_subparsers(dest="command")
    models_parser = subparsers.add_parser(
        "models",
        help="List or select chat and embedding models.",
    )
    models_subparsers = models_parser.add_subparsers(dest="models_command")

    list_chat = models_subparsers.add_parser(
        "list-chat",
        help="List available OpenRouter chat models.",
    )
    _add_filter_options(list_chat)

    list_embeddings = models_subparsers.add_parser(
        "list-embeddings",
        help="List available OpenRouter embedding models.",
    )
    _add_filter_options(list_embeddings)

    select_chat = models_subparsers.add_parser(
        "select-chat",
        help="Interactively select a chat model.",
    )
    _add_filter_options(select_chat)

    select_embedding = models_subparsers.add_parser(
        "select-embedding",
        help="Interactively select an embedding model.",
    )
    _add_filter_options(select_embedding)

    models_subparsers.add_parser(
        "current",
        help="Show persisted model selections.",
    )

    embeddings_parser = subparsers.add_parser(
        "embeddings",
        help="Generate embedding indexes from chunk JSONL files.",
    )
    embeddings_subparsers = embeddings_parser.add_subparsers(dest="embeddings_command")
    generate_embeddings = embeddings_subparsers.add_parser(
        "generate",
        help="Embed validated chunks into a non-overwriting output file.",
    )
    generate_embeddings.add_argument(
        "chunks_jsonl",
        type=Path,
        help="Path to the chunk JSONL file to embed.",
    )
    generate_embeddings.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output path for the embeddings JSONL file.",
    )
    generate_embeddings.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing valid checkpoint.",
    )
    inspect_embeddings = embeddings_subparsers.add_parser(
        "inspect",
        help="Inspect validated embedding index and manifest metadata.",
    )
    inspect_embeddings.add_argument(
        "index_path",
        type=Path,
        help="Path to the embeddings JSONL index to inspect.",
    )
    validate_embeddings = embeddings_subparsers.add_parser(
        "validate",
        help="Validate an embedding index against its manifest and chunk source.",
    )
    validate_embeddings.add_argument(
        "index_path",
        type=Path,
        help="Path to the embeddings JSONL index to validate.",
    )
    validate_embeddings.add_argument(
        "chunks_jsonl",
        type=Path,
        help="Path to the validated chunk JSONL source.",
    )

    retrieval_parser = subparsers.add_parser(
        "retrieval",
        help="Query a validated local embedding index.",
    )
    retrieval_subparsers = retrieval_parser.add_subparsers(dest="retrieval_command")
    query_retrieval = retrieval_subparsers.add_parser(
        "query",
        help="Embed one query explicitly and retrieve ranked source evidence.",
    )
    query_retrieval.add_argument(
        "index_path",
        type=Path,
        help="Path to the validated embeddings JSONL index.",
    )
    query_retrieval.add_argument(
        "chunks_jsonl",
        type=Path,
        help="Path to the validated chunk JSONL source.",
    )
    query_retrieval.add_argument(
        "query",
        help="User query text to embed and retrieve evidence for.",
    )
    query_retrieval.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of ranked evidence chunks to return.",
    )
    query_retrieval.add_argument(
        "--minimum-similarity",
        type=float,
        default=None,
        help="Inclusive minimum cosine similarity in [-1.0, 1.0].",
    )
    query_retrieval.add_argument(
        "--max-evidence-count",
        type=int,
        default=None,
        help="Absolute maximum number of evidence chunks for one query.",
    )

    chat_parser = subparsers.add_parser(
        "chat",
        help="Ask grounded questions and optionally continue an in-memory conversation.",
    )
    chat_parser.add_argument(
        "index_path",
        type=Path,
        help="Path to the validated embeddings JSONL index.",
    )
    chat_parser.add_argument(
        "chunks_jsonl",
        type=Path,
        help="Path to the validated chunk JSONL source for the index.",
    )
    chat_parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="Optional single question; omit for interactive chat.",
    )
    chat_parser.add_argument(
        "--conversation-id",
        default=None,
        help="Optional existing in-memory conversation identifier to continue.",
    )
    chat_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of ranked evidence chunks to retrieve.",
    )
    chat_parser.add_argument(
        "--minimum-similarity",
        type=float,
        default=None,
        help="Inclusive minimum cosine similarity in [-1.0, 1.0].",
    )
    chat_parser.add_argument(
        "--max-evidence-count",
        type=int,
        default=None,
        help="Absolute maximum number of evidence chunks for one query.",
    )
    return parser


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    transport: HttpTransport | None = None,
    embedding_transport: EmbeddingHttpTransport | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    chat_transport: ChatHttpTransport | None = None,
    chat_provider: ChatProvider | None = None,
    conversation_store: ConversationStore | None = None,
    store: ModelSelectionStore | None = None,
    input_fn: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
    error_output: TextIO = sys.stderr,
) -> int:
    """Run the CLI with optional dependency injection for tests."""

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command not in {"models", "embeddings", "retrieval", "chat"}:
        parser.print_help(output)
        return 0

    resolved_store = store if store is not None else ModelSelectionStore(args.selection_file)

    def resolve_settings() -> Settings:
        return settings if settings is not None else get_settings()

    try:
        if args.command == "embeddings":
            if args.embeddings_command is None:
                parser.print_help(output)
                return 0
            if args.embeddings_command == "inspect":
                embedding_commands = EmbeddingCommands(provider=None, output=output)
                return embedding_commands.inspect(args.index_path)
            if args.embeddings_command == "validate":
                embedding_commands = EmbeddingCommands(provider=None, output=output)
                return embedding_commands.validate(args.index_path, args.chunks_jsonl)
            provider = (
                embedding_provider
                if embedding_provider is not None
                else OpenRouterEmbeddingProvider.from_selection(
                    resolve_settings(),
                    store=resolved_store,
                    transport=embedding_transport,
                )
            )
            embedding_commands = EmbeddingCommands(provider=provider, output=output)
            return embedding_commands.generate(
                args.chunks_jsonl,
                output_path=args.output,
                resume=args.resume,
            )

        if args.command == "retrieval":
            if args.retrieval_command is None:
                parser.print_help(output)
                return 0
            provider = (
                embedding_provider
                if embedding_provider is not None
                else OpenRouterEmbeddingProvider.from_selection(
                    resolve_settings(),
                    store=resolved_store,
                    transport=embedding_transport,
                )
            )
            retrieval_commands = RetrievalCommands(provider=provider, output=output)
            return retrieval_commands.query(
                args.index_path,
                args.chunks_jsonl,
                args.query,
                top_k=args.top_k,
                minimum_similarity=args.minimum_similarity,
                max_evidence_count=args.max_evidence_count,
            )

        if args.command == "chat":
            loaded = load_embedding_index(args.index_path, args.chunks_jsonl)
            resolved_embedding = (
                embedding_provider
                if embedding_provider is not None
                else OpenRouterEmbeddingProvider.from_selection(
                    resolve_settings(),
                    store=resolved_store,
                    transport=embedding_transport,
                )
            )
            resolved_chat = (
                chat_provider
                if chat_provider is not None
                else OpenRouterChatProvider.from_selection(
                    resolve_settings(),
                    store=resolved_store,
                    transport=chat_transport,
                )
            )
            retrieval_config = build_retrieval_config(
                top_k=args.top_k,
                minimum_similarity=args.minimum_similarity,
                max_evidence_count=args.max_evidence_count,
            )
            application = StudyAgentApplication(
                index=loaded,
                embedding_provider=resolved_embedding,
                chat_provider=resolved_chat,
                conversation_store=conversation_store,
                retrieval_config=retrieval_config,
            )
            chat_commands = ChatCommands(
                application=application,
                output=output,
                input_fn=input_fn,
            )
            if args.question is not None:
                return chat_commands.ask_once(
                    args.question,
                    conversation_id=args.conversation_id,
                )
            return chat_commands.interactive(conversation_id=args.conversation_id)

        resolved_settings = resolve_settings()
        client = OpenRouterModelCatalogClient(
            resolved_settings.openrouter_base_url,
            resolved_settings.openrouter_api_key,
            transport=transport,
        )
        commands = ModelCommands(
            client=client,
            store=resolved_store,
            input_fn=input_fn,
            output=output,
            warning_output=error_output,
        )
        subcommand = args.models_command
        if subcommand is None:
            return commands.menu()
        if subcommand == "list-chat":
            return commands.list_models(
                KIND_CHAT,
                query=args.search,
                free_only=args.free_only,
            )
        if subcommand == "list-embeddings":
            return commands.list_models(
                KIND_EMBEDDING,
                query=args.search,
                free_only=args.free_only,
            )
        if subcommand == "select-chat":
            return commands.select_model(
                KIND_CHAT,
                query=args.search,
                free_only=args.free_only,
            )
        if subcommand == "select-embedding":
            return commands.select_model(
                KIND_EMBEDDING,
                query=args.search,
                free_only=args.free_only,
            )
        return commands.show_current()
    except (
        AnsweringError,
        ChatError,
        ConversationError,
        EmbeddingError,
        RetrievalError,
        ModelCatalogConfigurationError,
        ModelCatalogError,
        ModelSelectionError,
    ) as exc:
        print(f"Error: {exc}", file=error_output)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("Cancelled.", file=error_output)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Console-script entry point."""

    return run_cli(argv)
