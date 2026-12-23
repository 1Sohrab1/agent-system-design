"""Streamlit entry point for the Persian PDF assistant."""

import logging
from pathlib import Path
from typing import cast

import httpx
import streamlit as st

from assistant.config import load_settings
from assistant.document import UploadedDocument, extract_document_text, validate_pdf
from assistant.errors import AssistantError
from assistant.openrouter import ChatMessage, ask_question, create_client
from assistant.ui import inject_styles, render_header

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="دستیار سند PDF",
    layout="centered",
)


@st.cache_resource(show_spinner=False)
def _get_client(api_key: str, base_url: str) -> httpx.Client:
    """Return one cached OpenRouter client per application runtime."""
    return create_client(api_key, base_url=base_url)


@st.cache_resource(show_spinner=False)
def _extract_pdf(path_str: str, mtime_ns: int) -> UploadedDocument:
    """Extract PDF text once per runtime; mtime_ns participates only in the cache key."""
    return extract_document_text(Path(path_str))


def _get_messages() -> list[ChatMessage]:
    """Return the session's chat history, initializing it on first use."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    return cast(list[ChatMessage], st.session_state.messages)


def main() -> None:
    inject_styles()

    try:
        settings = load_settings()
    except AssistantError as error:
        st.error(error.message)
        st.stop()

    if render_header(settings.pdf_path.name):
        st.session_state.messages = []
        st.rerun()

    messages = _get_messages()

    pdf_path = settings.pdf_path.expanduser()
    try:
        validate_pdf(pdf_path)
    except AssistantError as error:
        st.error(error.message)
        st.stop()

    api_key = settings.openrouter_api_key.get_secret_value()
    try:
        document = _extract_pdf(str(pdf_path), pdf_path.stat().st_mtime_ns)
    except AssistantError as error:
        st.error(error.message)
        st.stop()

    for message in messages:
        with st.chat_message(message.role):
            st.markdown(message.text)

    prompt = st.chat_input("سؤال خود را دربارهٔ سند بپرسید…")
    if prompt is None or not prompt.strip():
        return
    prompt = prompt.strip()

    messages.append(ChatMessage(role="user", text=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("در حال نگارش پاسخ..."):
                answer = ask_question(
                    _get_client(api_key, settings.openrouter_base_url),
                    model=settings.openrouter_model,
                    document_text=document.text,
                    history=messages[:-1],
                    question=prompt,
                )
        except AssistantError as error:
            st.error(error.message)
            return
        except Exception:
            logger.exception("unexpected error while asking the model")
            st.error("خطای غیرمنتظره‌ای رخ داد. لطفاً دوباره تلاش کنید.")
            return
        messages.append(ChatMessage(role="assistant", text=answer))
        st.markdown(answer)


main()
