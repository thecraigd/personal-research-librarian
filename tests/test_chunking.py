"""Tests for chunking module."""

import pytest
from prl.chunking.splitter import TextSplitter
from prl.ingestion.base import ParsedDocument, TextBlock
from datetime import datetime


@pytest.fixture
def splitter():
    """Create a text splitter with small chunk size for testing."""
    return TextSplitter(chunk_size=50, chunk_overlap=10)


@pytest.fixture
def sample_document():
    """Create a sample parsed document."""
    return ParsedDocument(
        source_path="/test/doc.txt",
        filename="doc.txt",
        file_type="txt",
        title="Test Document",
        text_blocks=[
            TextBlock(
                text="This is the first paragraph. It has some content.",
                start_char=0,
                end_char=50,
            ),
            TextBlock(
                text="This is the second paragraph. It also has content that is longer.",
                start_char=52,
                end_char=118,
            ),
        ],
        created_at=datetime.now(),
        hash="abc123",
        page_count=1,
        word_count=20,
    )


def test_splitter_init(splitter):
    """Test splitter initialization."""
    assert splitter.chunk_size == 50
    assert splitter.chunk_overlap == 10


def test_split_short_document(splitter):
    """Test that short documents are kept as single chunks."""
    doc = ParsedDocument(
        source_path="/test/short.txt",
        filename="short.txt",
        file_type="txt",
        title="Short Doc",
        text_blocks=[
            TextBlock(text="Short text.", start_char=0, end_char=11)
        ],
        created_at=datetime.now(),
        hash="short123",
        page_count=1,
        word_count=2,
    )

    result = splitter.split_document(doc, "doc-123")

    assert len(result.chunks) == 1
    assert result.chunks[0].text == "Short text."


def test_split_document_creates_chunks(splitter, sample_document):
    """Test that longer documents are split into chunks."""
    result = splitter.split_document(sample_document, "doc-123")

    assert len(result.chunks) >= 1
    assert result.document_id == "doc-123"

    for chunk in result.chunks:
        assert chunk.document_id == "doc-123"
        assert chunk.text


def test_chunk_metadata(splitter, sample_document):
    """Test that chunk metadata is properly set."""
    result = splitter.split_document(sample_document, "doc-123")

    for i, chunk in enumerate(result.chunks):
        assert chunk.chunk_index == i
        assert chunk.token_count > 0


def test_empty_document():
    """Test handling of empty documents."""
    splitter = TextSplitter()
    doc = ParsedDocument(
        source_path="/test/empty.txt",
        filename="empty.txt",
        file_type="txt",
        title="Empty Doc",
        text_blocks=[],
        created_at=datetime.now(),
        hash="empty123",
        page_count=0,
        word_count=0,
    )

    result = splitter.split_document(doc, "doc-empty")
    assert len(result.chunks) == 0


def test_token_estimation():
    """Test token count estimation."""
    splitter = TextSplitter()

    # ~4 chars per token
    text = "a" * 400  # Should be ~100 tokens
    tokens = splitter._estimate_tokens(text)

    assert 95 <= tokens <= 105
