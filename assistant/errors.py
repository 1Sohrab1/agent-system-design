"""Application errors with Persian, user-safe messages and API error translation."""

import httpx


class AssistantError(Exception):
    """Base class for expected errors whose message is safe to show in the UI."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ConfigurationError(AssistantError):
    """Raised when required configuration is missing or invalid."""


class PdfValidationError(AssistantError):
    """Raised when the source PDF is missing, empty, or not a valid PDF."""


class OpenRouterServiceError(AssistantError):
    """Raised when an OpenRouter API call fails or returns no usable answer."""


def translate_api_error(error: httpx.HTTPStatusError | httpx.TransportError) -> str:
    """Map an OpenRouter or transport failure to a Persian message safe for the UI."""
    if isinstance(error, httpx.TimeoutException):
        return "زمان انتظار پاسخ از OpenRouter به پایان رسید. لطفاً دوباره تلاش کنید."
    if isinstance(error, httpx.TransportError):
        return "ارتباط با سرویس OpenRouter برقرار نشد. اتصال شبکه را بررسی کنید."
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        if status in (401, 403):
            return "کلید دسترسی OPENROUTER_API_KEY معتبر نیست یا مجوز کافی ندارد."
        if status == 400:
            return (
                "درخواست نامعتبر بود؛ OPENROUTER_API_KEY و OPENROUTER_MODEL را بررسی کنید. "
                f"(کد {status})"
            )
        if status == 401:
            return "کلید دسترسی OPENROUTER_API_KEY معتبر نیست."
        if status == 404:
            return "مدل انتخاب‌شده در OpenRouter یافت نشد. متغیر OPENROUTER_MODEL را بررسی کنید."
        if status == 429:
            return "محدودیت نرخ درخواست (rate limit) رخ داد. اندکی بعد دوباره تلاش کنید."
        if status >= 500:
            return "سرویس OpenRouter موقتاً در دسترس نیست. اندکی بعد دوباره تلاش کنید."
        return f"خطا در فراخوانی سرویس OpenRouter (کد {status})."
    return "خطای غیرمنتظره هنگام فراخوانی سرویس OpenRouter."
