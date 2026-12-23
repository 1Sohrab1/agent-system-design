from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

import study_agent.embeddings.persistence as persistence
from study_agent.chunking import ChunkContentKind
from study_agent.embeddings import (
    DEFAULT_EMBEDDINGS_DIR,
    EMBEDDING_VERSION,
    EmbeddingCheckpoint,
    EmbeddingPersistenceError,
    EmbeddingRecord,
    EmbeddingsOutputExistsError,
    EmbeddingVector,
    checkpoint_path_for,
    compute_input_sha256,
    default_embeddings_output_path,
    publish_checkpoint,
    read_embedding_records,
)

_MODEL = "synthetic/embedding-model:free"


def _record(
    index: int = 0,
    *,
    text: str = "synthetic chunk text",
    source_filename: str = "book.pdf",
    heading_path: tuple[str, ...] = (),
    vector: tuple[float, ...] = (0.1, 0.2),
) -> EmbeddingRecord:
    return EmbeddingRecord(
        embedding_version=EMBEDDING_VERSION,
        provider="fake-provider",
        requested_model=_MODEL,
        returned_model=_MODEL,
        dimensions=len(vector),
        chunk_id=hashlib.sha256(f"{source_filename}:{index}".encode()).hexdigest(),
        chunk_index=index,
        chunking_version="1",
        source_filename=source_filename,
        page_start=1,
        page_end=1,
        content_kind=ChunkContentKind.PROSE,
        heading_path=heading_path,
        overlap_chars=0,
        chunk_char_count=len(text),
        input_chars=len(text),
        input_sha256=compute_input_sha256(text),
        vector=EmbeddingVector(vector),
    )


def test_default_embeddings_output_path_is_deterministic_without_creating_files(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "indexes"
    source_path = tmp_path / "book.chunks.jsonl"

    first = default_embeddings_output_path(source_path, output_dir=output_dir)
    second = default_embeddings_output_path(source_path, output_dir=output_dir)

    assert first == second == output_dir / "book.embeddings.jsonl"
    assert (
        default_embeddings_output_path(tmp_path / "notes.jsonl", output_dir=output_dir)
        == output_dir / "notes.embeddings.jsonl"
    )
    assert not output_dir.exists()
    assert not source_path.exists()


def test_default_embeddings_directory_is_data_indexes() -> None:
    assert DEFAULT_EMBEDDINGS_DIR.name == "indexes"
    assert DEFAULT_EMBEDDINGS_DIR.parent.name == "data"


def test_checkpoint_path_derivation_is_deterministic_and_creates_nothing(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "book.embeddings.jsonl"

    first = checkpoint_path_for(output_path)
    second = checkpoint_path_for(output_path)

    assert first == second == tmp_path / "book.embeddings.jsonl.partial"
    assert not output_path.exists()
    assert not first.exists()
    assert list(tmp_path.iterdir()) == []


def test_create_checkpoint_exclusively_and_reject_existing_without_changes(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    record = _record(0)

    with EmbeddingCheckpoint.create(checkpoint) as writer:
        assert writer.path == checkpoint
        assert read_embedding_records(checkpoint) == ()
        writer.append_batch([record])

    before = checkpoint.read_bytes()
    with pytest.raises(EmbeddingPersistenceError, match="already exists") as exc_info:
        EmbeddingCheckpoint.create(checkpoint)

    assert exc_info.value.path == checkpoint
    assert isinstance(exc_info.value.__cause__, FileExistsError)
    assert checkpoint.read_bytes() == before


def test_write_one_batch_and_read_it_back(tmp_path: Path) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    record = _record(0)

    with EmbeddingCheckpoint.create(checkpoint) as writer:
        writer.append_batch([record])

    assert read_embedding_records(checkpoint) == (record,)
    raw = checkpoint.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert raw.count("\n") == 1


def test_append_multiple_batches_preserves_order_and_fsyncs_each_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    records = tuple(_record(index, text=f"chunk {index}") for index in range(5))
    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def counting_fsync(descriptor: int) -> None:
        fsync_calls.append(descriptor)
        real_fsync(descriptor)

    monkeypatch.setattr(persistence.os, "fsync", counting_fsync)
    with EmbeddingCheckpoint.create(checkpoint) as writer:
        writer.append_batch(records[:2])
        writer.append_batch(records[2:])

    assert len(fsync_calls) == 2
    assert read_embedding_records(checkpoint) == records


def test_utf8_persian_records_round_trip(tmp_path: Path) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    record = _record(
        0,
        text="متن نمونه ۱۲۳",
        source_filename="کتاب.pdf",
        heading_path=("فصل اول", "مقدمه"),
        vector=(0.25, -1.5),
    )

    with EmbeddingCheckpoint.create(checkpoint) as writer:
        writer.append_batch([record])

    assert read_embedding_records(checkpoint) == (record,)
    raw = checkpoint.read_text(encoding="utf-8")
    assert "کتاب.pdf" in raw
    assert "فصل اول" in raw


def test_reopen_existing_checkpoint_appends_without_modifying_prior_records(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    first = (_record(0),)
    second = (_record(1),)

    with EmbeddingCheckpoint.create(checkpoint) as writer:
        writer.append_batch(first)
    first_prefix = checkpoint.read_bytes()
    assert first_prefix.endswith(b"\n")

    with EmbeddingCheckpoint.open(checkpoint) as writer:
        assert writer.path == checkpoint
        writer.append_batch(second)

    assert checkpoint.read_bytes().startswith(first_prefix)
    assert read_embedding_records(checkpoint) == first + second


def test_open_rejects_corrupted_checkpoint_without_changing_it(tmp_path: Path) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    checkpoint.write_text('{"chunk_id": "incomplete\n', encoding="utf-8")
    before = checkpoint.read_bytes()

    with pytest.raises(
        EmbeddingPersistenceError,
        match="line 1 is not a valid embedding record",
    ):
        EmbeddingCheckpoint.open(checkpoint)

    assert checkpoint.read_bytes() == before


def test_open_rejects_complete_checkpoint_without_trailing_newline_unchanged(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    record = _record(0)
    checkpoint.write_text(record.model_dump_json(), encoding="utf-8")
    before = checkpoint.read_bytes()

    assert read_embedding_records(checkpoint) == (record,)
    with pytest.raises(
        EmbeddingPersistenceError,
        match="checkpoint must end with a newline before resuming",
    ) as exc_info:
        EmbeddingCheckpoint.open(checkpoint)

    assert checkpoint.read_bytes() == before
    assert exc_info.value.path == checkpoint


def test_open_allows_empty_checkpoint_for_append(tmp_path: Path) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    with EmbeddingCheckpoint.create(checkpoint):
        pass

    with EmbeddingCheckpoint.open(checkpoint) as writer:
        writer.append_batch([_record(0)])

    assert read_embedding_records(checkpoint) == (_record(0),)


def test_read_rejects_duplicate_chunk_id(tmp_path: Path) -> None:
    path = tmp_path / "book.embeddings.jsonl"
    record = _record(0)
    serialized = record.model_dump_json()
    path.write_text(f"{serialized}\n{serialized}\n", encoding="utf-8")

    with pytest.raises(
        EmbeddingPersistenceError,
        match="line 2 has a duplicate chunk_id",
    ):
        read_embedding_records(path)


def test_read_rejects_invalid_json_without_leaking_raw_content(tmp_path: Path) -> None:
    path = tmp_path / "book.embeddings.jsonl"
    secret = "SECRET_RAW_JSON_CONTENT_123"
    path.write_text(
        _record(0).model_dump_json() + f'\n{{"secret": "{secret}"}}\n',
        encoding="utf-8",
    )

    with pytest.raises(
        EmbeddingPersistenceError,
        match="line 2 is not a valid embedding record",
    ) as exc_info:
        read_embedding_records(path)

    assert secret not in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, ValidationError)


def test_read_rejects_incomplete_final_line(tmp_path: Path) -> None:
    path = tmp_path / "book.embeddings.jsonl"
    path.write_text(
        _record(0).model_dump_json() + '\n{"chunk_id": "incomplete',
        encoding="utf-8",
    )

    with pytest.raises(
        EmbeddingPersistenceError,
        match="line 2 is not a valid embedding record",
    ):
        read_embedding_records(path)


def test_read_accepts_complete_final_line_without_newline(tmp_path: Path) -> None:
    path = tmp_path / "book.embeddings.jsonl"
    record = _record(0)
    path.write_text(record.model_dump_json(), encoding="utf-8")

    assert read_embedding_records(path) == (record,)


@pytest.mark.parametrize("blank_line", ["\n", "   \n", "\t\n"], ids=["empty", "spaces", "tab"])
def test_read_rejects_blank_lines(tmp_path: Path, blank_line: str) -> None:
    path = tmp_path / "book.embeddings.jsonl"
    path.write_text(_record(0).model_dump_json() + "\n" + blank_line, encoding="utf-8")

    with pytest.raises(EmbeddingPersistenceError, match="line 2 is blank"):
        read_embedding_records(path)


def test_read_rejects_missing_file_without_creating_it(tmp_path: Path) -> None:
    path = tmp_path / "missing.embeddings.jsonl"

    with pytest.raises(EmbeddingPersistenceError, match="does not exist") as exc_info:
        read_embedding_records(path)

    assert exc_info.value.path == path
    assert isinstance(exc_info.value.__cause__, FileNotFoundError)
    assert not path.exists()


def test_read_rejects_directory_path(tmp_path: Path) -> None:
    with pytest.raises(EmbeddingPersistenceError, match="is a directory"):
        read_embedding_records(tmp_path)


def test_read_rejects_non_regular_file(tmp_path: Path) -> None:
    fifo = tmp_path / "records.fifo"
    os.mkfifo(fifo)

    with pytest.raises(EmbeddingPersistenceError, match="not a regular file"):
        read_embedding_records(fifo)


def test_read_rejects_symlink_without_changing_target(tmp_path: Path) -> None:
    target = tmp_path / "target.embeddings.jsonl"
    target.write_text(_record(0).model_dump_json() + "\n", encoding="utf-8")
    before = target.read_bytes()
    link = tmp_path / "link.embeddings.jsonl"
    link.symlink_to(target)

    with pytest.raises(EmbeddingPersistenceError, match="symbolic link") as exc_info:
        read_embedding_records(link)

    assert exc_info.value.path == link
    assert link.is_symlink()
    assert target.read_bytes() == before


def test_read_rejects_dangling_symlink(tmp_path: Path) -> None:
    target = tmp_path / "missing.embeddings.jsonl"
    link = tmp_path / "dangling.embeddings.jsonl"
    link.symlink_to(target)

    with pytest.raises(EmbeddingPersistenceError, match="symbolic link") as exc_info:
        read_embedding_records(link)

    assert exc_info.value.path == link
    assert link.is_symlink()
    assert not target.exists()


def test_open_rejects_symlink_without_changing_target(tmp_path: Path) -> None:
    target = tmp_path / "target.embeddings.jsonl.partial"
    with EmbeddingCheckpoint.create(target) as writer:
        writer.append_batch([_record(0)])
    before = target.read_bytes()
    link = tmp_path / "link.embeddings.jsonl.partial"
    link.symlink_to(target)

    with pytest.raises(EmbeddingPersistenceError, match="symbolic link") as exc_info:
        EmbeddingCheckpoint.open(link)

    assert exc_info.value.path == link
    assert link.is_symlink()
    assert target.read_bytes() == before


def test_open_rejects_dangling_symlink(tmp_path: Path) -> None:
    target = tmp_path / "missing.embeddings.jsonl.partial"
    link = tmp_path / "dangling.embeddings.jsonl.partial"
    link.symlink_to(target)

    with pytest.raises(EmbeddingPersistenceError, match="symbolic link") as exc_info:
        EmbeddingCheckpoint.open(link)

    assert exc_info.value.path == link
    assert link.is_symlink()
    assert not target.exists()


def test_read_rejects_unreadable_file_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "book.embeddings.jsonl"
    path.write_text(_record(0).model_dump_json() + "\n", encoding="utf-8")
    secret = "SECRET_PERMISSION_DETAIL_123"

    def failing_open(self: Path, *args: object, **kwargs: object) -> object:
        raise PermissionError(secret)

    monkeypatch.setattr(Path, "open", failing_open)

    with pytest.raises(
        EmbeddingPersistenceError,
        match=r"cannot read embedding records \(PermissionError\)",
    ) as exc_info:
        read_embedding_records(path)

    assert secret not in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, PermissionError)


def test_append_rejects_invalid_record_objects_without_changing_checkpoint(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    valid = _record(0)
    malformed = valid.model_copy(update={"dimensions": 999})

    with EmbeddingCheckpoint.create(checkpoint) as writer:
        writer.append_batch([valid])
        before = checkpoint.read_bytes()
        with pytest.raises(
            EmbeddingPersistenceError,
            match="invalid embedding record",
        ):
            writer.append_batch([object()])  # type: ignore[list-item]
        with pytest.raises(
            EmbeddingPersistenceError,
            match="invalid embedding record",
        ):
            writer.append_batch([malformed])
        assert checkpoint.read_bytes() == before


def test_append_rejects_duplicate_chunk_ids_within_single_batch(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    duplicate = _record(0)
    writer = EmbeddingCheckpoint.create(checkpoint)
    try:
        before = checkpoint.read_bytes()
        with pytest.raises(
            EmbeddingPersistenceError,
            match="record batch contains a duplicate chunk_id",
        ):
            writer.append_batch([duplicate, duplicate])
        assert checkpoint.read_bytes() == before
        writer.append_batch([duplicate])
    finally:
        writer.close()

    assert read_embedding_records(checkpoint) == (duplicate,)


def test_append_rejects_duplicate_chunk_id_against_earlier_batch(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    first = _record(0)
    second = _record(1)
    writer = EmbeddingCheckpoint.create(checkpoint)
    try:
        writer.append_batch([first])
        before = checkpoint.read_bytes()
        with pytest.raises(
            EmbeddingPersistenceError,
            match="record batch contains a duplicate chunk_id",
        ):
            writer.append_batch([second, first])
        assert checkpoint.read_bytes() == before
        writer.append_batch([second])
    finally:
        writer.close()

    assert read_embedding_records(checkpoint) == (first, second)


def test_open_rejects_duplicate_chunk_id_against_loaded_records(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    first = _record(0)
    second = _record(1)
    with EmbeddingCheckpoint.create(checkpoint) as writer:
        writer.append_batch([first])
    before = checkpoint.read_bytes()

    with EmbeddingCheckpoint.open(checkpoint) as writer:
        with pytest.raises(
            EmbeddingPersistenceError,
            match="record batch contains a duplicate chunk_id",
        ):
            writer.append_batch([first])
        assert checkpoint.read_bytes() == before
        writer.append_batch([second])

    assert read_embedding_records(checkpoint) == (first, second)


def test_append_rejects_empty_batch_and_closed_writer(tmp_path: Path) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    writer = EmbeddingCheckpoint.create(checkpoint)

    with pytest.raises(EmbeddingPersistenceError, match="at least one embedding record"):
        writer.append_batch([])
    writer.close()
    writer.close()
    with pytest.raises(EmbeddingPersistenceError, match="checkpoint is closed"):
        writer.append_batch([_record(0)])
    assert read_embedding_records(checkpoint) == ()


def test_failed_append_fsync_rolls_back_new_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    first = _record(0)
    writer = EmbeddingCheckpoint.create(checkpoint)
    try:
        writer.append_batch([first])
        before = checkpoint.read_bytes()
        real_fsync = os.fsync
        secret = "SECRET_FSYNC_DETAIL_123"
        call_count = [0]

        def fail_first_fsync(descriptor: int) -> None:
            call_count[0] += 1
            if call_count[0] == 1:
                raise OSError(secret)
            real_fsync(descriptor)

        with monkeypatch.context() as context:
            context.setattr(persistence.os, "fsync", fail_first_fsync)
            with pytest.raises(
                EmbeddingPersistenceError,
                match=r"cannot append embedding records \(OSError\)",
            ) as exc_info:
                writer.append_batch([_record(1)])

            assert secret not in str(exc_info.value)
            assert isinstance(exc_info.value.__cause__, OSError)
            assert checkpoint.read_bytes() == before
            assert read_embedding_records(checkpoint) == (first,)

        writer.append_batch([_record(1)])
    finally:
        writer.close()

    assert read_embedding_records(checkpoint) == (_record(0), _record(1))


def test_publish_checkpoint_atomically_removes_checkpoint_only_after_success(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    records = (_record(0), _record(1))

    with EmbeddingCheckpoint.create(checkpoint) as writer:
        writer.append_batch(records)
    checkpoint_bytes = checkpoint.read_bytes()

    published = publish_checkpoint(checkpoint, output_path)

    assert published == output_path
    assert output_path.is_file()
    assert output_path.read_bytes() == checkpoint_bytes
    assert not checkpoint.exists()
    assert read_embedding_records(output_path) == records


def test_publish_refuses_to_overwrite_existing_output_and_keeps_checkpoint(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    output_path.write_text("ORIGINAL OUTPUT\n", encoding="utf-8")
    with EmbeddingCheckpoint.create(checkpoint) as writer:
        writer.append_batch([_record(0)])
    checkpoint_bytes = checkpoint.read_bytes()

    with pytest.raises(EmbeddingsOutputExistsError) as exc_info:
        publish_checkpoint(checkpoint, output_path)

    assert exc_info.value.path == output_path
    assert isinstance(exc_info.value.__cause__, FileExistsError)
    assert output_path.read_text(encoding="utf-8") == "ORIGINAL OUTPUT\n"
    assert checkpoint.read_bytes() == checkpoint_bytes


def test_publish_failure_preserves_checkpoint_and_does_not_create_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    with EmbeddingCheckpoint.create(checkpoint) as writer:
        writer.append_batch([_record(0)])
    checkpoint_bytes = checkpoint.read_bytes()
    secret = "SECRET_LINK_DETAIL_123"

    def failing_link(source: object, destination: object) -> None:
        raise OSError(secret)

    with monkeypatch.context() as context:
        context.setattr(persistence.os, "link", failing_link)
        with pytest.raises(
            EmbeddingPersistenceError,
            match=r"cannot publish embedding output \(OSError\)",
        ) as exc_info:
            publish_checkpoint(checkpoint, output_path)

    assert secret not in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, OSError)
    assert not output_path.exists()
    assert checkpoint.read_bytes() == checkpoint_bytes


def test_publish_keeps_checkpoint_if_checkpoint_removal_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    record = _record(0)
    with EmbeddingCheckpoint.create(checkpoint) as writer:
        writer.append_batch([record])

    def failing_unlink(path: object) -> None:
        raise OSError("SECRET_UNLINK_DETAIL")

    with monkeypatch.context() as context:
        context.setattr(persistence.os, "unlink", failing_unlink)
        with pytest.raises(
            EmbeddingPersistenceError,
            match="published output but could not remove checkpoint",
        ) as exc_info:
            publish_checkpoint(checkpoint, output_path)

    assert "SECRET_UNLINK_DETAIL" not in str(exc_info.value)
    assert output_path.is_file()
    assert read_embedding_records(output_path) == (record,)
    assert checkpoint.is_file()


def test_publish_rejects_empty_or_corrupt_checkpoint(tmp_path: Path) -> None:
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)

    with EmbeddingCheckpoint.create(checkpoint):
        pass
    with pytest.raises(EmbeddingPersistenceError, match="contains no embedding records"):
        publish_checkpoint(checkpoint, output_path)
    assert checkpoint.exists()
    assert not output_path.exists()

    checkpoint.write_text("{broken\n", encoding="utf-8")
    before = checkpoint.read_bytes()
    with pytest.raises(
        EmbeddingPersistenceError,
        match="line 1 is not a valid embedding record",
    ):
        publish_checkpoint(checkpoint, output_path)
    assert checkpoint.read_bytes() == before
    assert not output_path.exists()


def test_publish_rejects_checkpoint_and_output_in_different_directories(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "checkpoints" / "book.embeddings.jsonl.partial"
    output_path = tmp_path / "indexes" / "book.embeddings.jsonl"
    with EmbeddingCheckpoint.create(checkpoint) as writer:
        writer.append_batch([_record(0)])
    before = checkpoint.read_bytes()

    with pytest.raises(
        EmbeddingPersistenceError,
        match="must be in the same directory",
    ):
        publish_checkpoint(checkpoint, output_path)

    assert not output_path.exists()
    assert checkpoint.read_bytes() == before


def test_serialized_records_do_not_contain_full_chunk_text(tmp_path: Path) -> None:
    checkpoint = tmp_path / "book.embeddings.jsonl.partial"
    secret_text = "UNIQUE_FULL_CHUNK_TEXT_SECRET_123"
    record = _record(0, text=secret_text)

    with EmbeddingCheckpoint.create(checkpoint) as writer:
        writer.append_batch([record])

    serialized = checkpoint.read_text(encoding="utf-8")
    assert secret_text not in serialized
    assert "UNIQUE_FULL_CHUNK_TEXT" not in serialized
    assert "text" not in record.model_dump()
    assert "text" not in EmbeddingRecord.model_fields
