from pathlib import Path
import pytest

from krd_ai.multilingual import extract_gutenberg_text, split_paragraphs


def test_extract_gutenberg_requires_markers_and_public_domain_header():
    raw = """This eBook is public domain in the United States.
*** START OF THE PROJECT GUTENBERG EBOOK TEST ***
This is a sufficiently long body paragraph for the test fixture.
*** END OF THE PROJECT GUTENBERG EBOOK TEST ***"""
    body, header = extract_gutenberg_text(raw, "Copyright | Public domain in the USA.")
    assert "sufficiently long body" in body
    assert "This eBook" in header


def test_extract_gutenberg_rejects_missing_rights_statement():
    raw = """Header without rights statement.
*** START OF THE PROJECT GUTENBERG EBOOK TEST ***
Some text.
*** END OF THE PROJECT GUTENBERG EBOOK TEST ***"""
    with pytest.raises(ValueError, match="catalog page"):
        extract_gutenberg_text(raw, "Copyright | Copyrighted under license.")


def test_extract_gutenberg_rejects_missing_markers():
    with pytest.raises(ValueError, match="markers"):
        extract_gutenberg_text("plain text without ebook markers", "Public domain in the USA.")


def test_split_paragraphs_filters_short_and_splits_long_text():
    text = "Short.\n\n" + ("word " * 1200)
    parts = split_paragraphs(text, max_chars=500)
    assert len(parts) > 1
    assert all(100 <= len(part) <= 500 for part in parts)
