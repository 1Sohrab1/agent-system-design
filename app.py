"""Streamlit entry point for the Persian PDF assistant."""

import logging
from pathlib import Path
from typing import cast

import streamlit as st
from google import genai

from assistant.config import load_settings
from assistant.document import UploadedDocument, upload_document, validate_pdf
from assistant.errors import AssistantError
from assistant.gemini import ChatMessage, ask_question, create_client
from assistant.ui import inject_styles, render_header

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="دستیار سند PDF",
    layout="centered",
)


@st.cache_resource(show_spinner=False)
def _get_client(api_key: str) -> genai.Client:
    """Return one cached Gemini client per application runtime."""
    return create_client(api_key)


@st.cache_resource(show_spinner=False)
def _upload_pdf(path_str: str, mtime_ns: int, api_key: str) -> UploadedDocument:
    """Upload the fixed PDF once per runtime; mtime_ns participates only in the cache key."""
    return upload_document(_get_client(api_key), Path(path_str))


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

    api_key = settings.gemini_api_key.get_secret_value()
    try:
        with st.spinner("در حال بارگذاری سند..."):
            document = _upload_pdf(str(pdf_path), pdf_path.stat().st_mtime_ns, api_key)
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
                    _get_client(api_key),
                    model=settings.gemini_model,
                    file_uri=document.uri,
                    mime_type=document.mime_type,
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
