"""Tests for document ingestion module."""

import pytest
from pathlib import Path
import tempfile
import os

from prl.ingestion import get_parser, MarkdownParser, TextParser, HTMLParser


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


def test_get_parser_markdown():
    """Test parser selection for markdown files."""
    parser = get_parser("test.md")
    assert isinstance(parser, MarkdownParser)


def test_get_parser_text():
    """Test parser selection for text files."""
    parser = get_parser("test.txt")
    assert isinstance(parser, TextParser)


def test_get_parser_html():
    """Test parser selection for HTML files."""
    parser = get_parser("test.html")
    assert isinstance(parser, HTMLParser)


def test_get_parser_unknown():
    """Test parser selection for unknown files falls back to text."""
    parser = get_parser("test.xyz")
    assert isinstance(parser, TextParser)


def test_text_parser(temp_dir):
    """Test plain text parsing."""
    test_file = temp_dir / "test.txt"
    test_file.write_text("Hello, this is a test document.\nWith multiple lines.")

    parser = TextParser()
    result = parser.parse(test_file)

    assert result.filename == "test.txt"
    assert result.file_type == "txt"
    assert "Hello" in result.full_text
    assert result.word_count > 0


def test_markdown_parser_with_frontmatter(temp_dir):
    """Test markdown parsing with YAML frontmatter."""
    test_file = temp_dir / "test.md"
    test_file.write_text("""---
title: Test Title
tags: python, testing
---

# Main Heading

This is the content.

## Subheading

More content here.
""")

    parser = MarkdownParser()
    result = parser.parse(test_file)

    assert result.title == "Test Title"
    assert "python" in result.tags
    assert len(result.text_blocks) >= 1


def test_markdown_parser_sections(temp_dir):
    """Test that markdown sections are properly detected."""
    test_file = temp_dir / "test.md"
    test_file.write_text("""# Introduction

First paragraph.

## Methods

Second paragraph.

## Results

Third paragraph.
""")

    parser = MarkdownParser()
    result = parser.parse(test_file)

    # Should have multiple sections
    assert len(result.text_blocks) >= 2

    # Check section titles
    section_titles = [b.section_title for b in result.text_blocks if b.section_title]
    assert any("Introduction" in t for t in section_titles) or any("Methods" in t for t in section_titles)


def test_html_parser(temp_dir):
    """Test HTML parsing."""
    test_file = temp_dir / "test.html"
    test_file.write_text("""<!DOCTYPE html>
<html>
<head>
    <title>Test Page</title>
</head>
<body>
    <h1>Main Heading</h1>
    <p>This is a paragraph with some content.</p>
    <h2>Section Two</h2>
    <p>More content here in the second section.</p>
</body>
</html>
""")

    parser = HTMLParser()
    result = parser.parse(test_file)

    assert result.title == "Test Page"
    assert result.file_type == "html"
    assert "paragraph" in result.full_text.lower()


def test_html_parser_removes_scripts(temp_dir):
    """Test that HTML parser removes script tags."""
    test_file = temp_dir / "test.html"
    test_file.write_text("""<!DOCTYPE html>
<html>
<body>
    <p>Visible content</p>
    <script>alert('should not appear');</script>
</body>
</html>
""")

    parser = HTMLParser()
    result = parser.parse(test_file)

    assert "alert" not in result.full_text


def test_hash_computation(temp_dir):
    """Test that file hash is computed consistently."""
    test_file = temp_dir / "test.txt"
    test_file.write_text("Test content for hashing.")

    parser = TextParser()
    result1 = parser.parse(test_file)
    result2 = parser.parse(test_file)

    assert result1.hash == result2.hash

    # Modify file and check hash changes
    test_file.write_text("Different content.")
    result3 = parser.parse(test_file)

    assert result1.hash != result3.hash
