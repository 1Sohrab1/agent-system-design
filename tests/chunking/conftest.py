from __future__ import annotations

import hashlib
from collections.abc import Callable

import pytest

from study_agent.cleaning.models import CleanedPage, CleaningWarning
from study_agent.extraction.models import ExtractionWarning

PageFactory = Callable[..., CleanedPage]


@pytest.fixture
def make_cleaned_page() -> PageFactory:
    def factory(
        text: str,
        *,
        page_number: int = 1,
        source_filename: str = "book.pdf",
        extraction_warnings: tuple[ExtractionWarning, ...] = (),
        cleaning_warnings: tuple[CleaningWarning, ...] = (),
    ) -> CleanedPage:
        return CleanedPage(
            source_filename=source_filename,
            page_number=page_number,
            source_raw_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            cleaned_text=text,
            extraction_warnings=extraction_warnings,
            cleaning_warnings=cleaning_warnings,
            transformations=(),
        )

    return factory


@pytest.fixture
def make_pages(make_cleaned_page: PageFactory) -> Callable[..., tuple[CleanedPage, ...]]:
    def factory(*texts: str, start_page: int = 1, **kwargs: object) -> tuple[CleanedPage, ...]:
        return tuple(
            make_cleaned_page(text, page_number=start_page + index, **kwargs)
            for index, text in enumerate(texts)
        )

    return factory
