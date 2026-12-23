"""Application errors with Persian, user-safe messages and API error translation."""

import httpx
from google.genai import errors as genai_errors


class AssistantError(Exception):
    """Base class for expected errors whose message is safe to show in the UI."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ConfigurationError(AssistantError):
    """Raised when required configuration is missing or invalid."""


class PdfValidationError(AssistantError):
    """Raised when the source PDF is missing, empty, or not a valid PDF."""


class GeminiServiceError(AssistantError):
    """Raised when a Gemini API call fails or returns no usable answer."""


def translate_api_error(error: genai_errors.APIError | httpx.TransportError) -> str:
    """Map a Gemini or transport failure to a Persian message safe for the UI."""
    if isinstance(error, httpx.TimeoutException):
        return "زمان انتظار پاسخ از Gemini به پایان رسید. لطفاً دوباره تلاش کنید."
    if isinstance(error, httpx.TransportError):
        return "ارتباط با سرویس Gemini برقرار نشد. اتصال شبکه را بررسی کنید."
    if isinstance(error, genai_errors.APIError):
        code = error.code
        if code in (401, 403):
            return "کلید دسترسی GEMINI_API_KEY معتبر نیست یا مجوز کافی ندارد."
        if code == 400:
            return f"درخواست نامعتبر بود؛ GEMINI_API_KEY و GEMINI_MODEL را بررسی کنید. (کد {code})"
        if code == 404:
            return "مدل انتخاب‌شده در سرویس Gemini یافت نشد. متغیر GEMINI_MODEL را بررسی کنید."
        if code == 429:
            return "محدودیت نرخ درخواست (rate limit) رخ داد. اندکی بعد دوباره تلاش کنید."
        if code >= 500:
            return "سرویس Gemini موقتاً در دسترس نیست. اندکی بعد دوباره تلاش کنید."
        return f"خطا در فراخوانی سرویس Gemini (کد {code})."
    return "خطای غیرمنتظره هنگام فراخوانی سرویس Gemini."
