"""Pydantic models for PRL data structures."""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field
import uuid


def generate_uuid() -> str:
    """Generate a new UUID string."""
    return str(uuid.uuid4())


class DocumentMetadata(BaseModel):
    """Metadata for an ingested document."""

    id: str = Field(default_factory=generate_uuid)
    source_path: str
    filename: str
    file_type: str  # pdf, md, txt, html, bookmark
    title: str
    created_at: datetime
    indexed_at: datetime = Field(default_factory=datetime.now)
    hash: str  # SHA-256 of file contents
    page_count: int = 0
    word_count: int = 0
    tags: list[str] = Field(default_factory=list)


class ChunkMetadata(BaseModel):
    """Metadata for a document chunk."""

    id: str = Field(default_factory=generate_uuid)
    document_id: str
    chunk_index: int
    text: str
    token_count: int
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    start_char: int
    end_char: int


class RetrievalResult(BaseModel):
    """Result from a similarity search."""

    chunk: ChunkMetadata
    document: DocumentMetadata
    score: float


class QueryResponse(BaseModel):
    """Response from a query to the LLM."""

    answer: str
    citations: list[dict]
    confidence: str
    sources_used: int
    chunks_retrieved: int
