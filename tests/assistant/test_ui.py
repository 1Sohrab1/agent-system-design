"""Tests for the Streamlit UI helpers."""

from typing import cast
from unittest.mock import MagicMock

import pytest
import streamlit as st

from assistant import ui


@pytest.fixture
def markdown_mock(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Capture the st.markdown call made by the stylesheet injection."""
    mock = MagicMock()
    monkeypatch.setattr(st, "markdown", mock)
    return mock


def test_inject_styles_wraps_css_in_style_tag(markdown_mock: MagicMock) -> None:
    """Raw CSS rendered as markdown text is the bug; it must be a <style> block."""
    ui.inject_styles()

    markdown_mock.assert_called_once()
    call = markdown_mock.call_args
    html = cast(str, call.args[0])
    assert html.startswith("<style>")
    assert html.endswith("</style>")
    assert ".stApp" in html
    assert call.kwargs["unsafe_allow_html"] is True


def test_inject_styles_loads_stylesheet_from_disk(markdown_mock: MagicMock) -> None:
    """The injected block must be the actual content of style.css."""
    expected = ui._STYLE_PATH.read_text(encoding="utf-8")
    ui.inject_styles()

    html = cast(str, markdown_mock.call_args.args[0])
    assert expected in html
