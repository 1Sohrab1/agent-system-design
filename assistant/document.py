"""Validation and one-time upload of the fixed source PDF to the Gemini Files API."""

import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from assistant.errors import GeminiServiceError, PdfValidationError, translate_api_error

_PDF_MAGIC = b"%PDF-"
_UPLOAD_TIMEOUT_SECONDS = 60.0
_POLL_INTERVAL_SECONDS = 1.0


@dataclass(frozen=True, slots=True)
class UploadedDocument:
    """Reference to the PDF as stored by the Gemini Files API."""

    uri: str
    mime_type: str


def validate_pdf(path: Path) -> None:
    """Ensure the document exists and looks like a PDF; raise PdfValidationError otherwise."""
    if not path.exists():
        raise PdfValidationError(f"فایل سند یافت نشد: {path}")
    if not path.is_file():
        raise PdfValidationError(f"مسیر سند یک فایل نیست: {path}")
    try:
        if path.stat().st_size == 0:
            raise PdfValidationError(f"فایل سند خالی است: {path}")
        with path.open("rb") as handle:
            header = handle.read(len(_PDF_MAGIC))
    except OSError as error:
        raise PdfValidationError(f"خواندن فایل سند ممکن نشد: {path}") from error
    if header != _PDF_MAGIC:
        raise PdfValidationError(f"فایل سند یک PDF معتبر نیست: {path}")


def upload_document(client: genai.Client, path: Path) -> UploadedDocument:
    """Validate and upload the PDF, waiting until the Files API reports it ready."""
    validate_pdf(path)
    try:
        uploaded = client.files.upload(file=path)
        ready = wait_for_active(client, uploaded)
    except (genai_errors.APIError, httpx.TransportError) as error:
        raise GeminiServiceError(translate_api_error(error)) from error
    if ready.uri is None or ready.mime_type is None:
        raise GeminiServiceError("سند بارگذاری شد اما اطلاعات فایل دریافتی ناقص بود.")
    return UploadedDocument(uri=ready.uri, mime_type=ready.mime_type)


def wait_for_active(client: genai.Client, uploaded: types.File) -> types.File:
    """Poll the uploaded file until ACTIVE, FAILED, or the deadline passes."""
    name = uploaded.name
    if name is None:
        raise GeminiServiceError("پاسخ سرویس فایل Gemini نامعتبر بود.")
    deadline = time.monotonic() + _UPLOAD_TIMEOUT_SECONDS
    current = uploaded
    while current.state != types.FileState.ACTIVE:
        if current.state == types.FileState.FAILED:
            raise GeminiServiceError("پردازش سند در سرویس Gemini ناموفق بود.")
        if time.monotonic() >= deadline:
            raise GeminiServiceError("زمان انتظار برای آماده‌شدن سند به پایان رسید.")
        time.sleep(_POLL_INTERVAL_SECONDS)
        current = client.files.get(name=name)
    return current
