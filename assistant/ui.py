"""Streamlit UI helpers: stylesheet injection, page header, and assistant identity."""

from pathlib import Path

import streamlit as st

ASSISTANT_TITLE = "🐱KITTY ASSISTANT🐱"
RESET_LABEL = "پاک کردن گفتگو"

_STYLE_PATH = Path(__file__).with_name("style.css")


def inject_styles() -> None:
    """Inject the Ghostty-themed RTL stylesheet as a <style> block.

    The CSS must be wrapped in <style> tags: raw CSS passed to st.markdown is
    parsed as plain text and rendered on the page instead of being applied.
    """
    css = _STYLE_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)


def render_header(document_name: str) -> bool:
    """Render the title, document identity, and reset button.

    Returns True when the user asked to reset the conversation.
    """
    title_col, reset_col = st.columns([4, 1], vertical_alignment="center")
    with title_col:
        st.markdown(f"### {ASSISTANT_TITLE}")
        st.caption(f"منبع پاسخ‌ها: سند `{document_name}`")
    with reset_col:
        return st.button(RESET_LABEL, width="stretch")
