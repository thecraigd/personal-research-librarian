"""Text chunking strategies for document processing."""

import re
from dataclasses import dataclass
from typing import Optional

from prl.ingestion.base import ParsedDocument, TextBlock
from prl.models.schemas import ChunkMetadata


@dataclass
class ChunkResult:
    """Result of chunking a document."""

    document_id: str
    chunks: list[ChunkMetadata]


class TextSplitter:
    """Semantic text splitter with overlap and section awareness."""

    # Approximate characters per token
    CHARS_PER_TOKEN = 4

    def __init__(
        self,
        chunk_size: int = 500,  # tokens
        chunk_overlap: int = 50,  # tokens
    ):
        """Initialize the text splitter.

        Args:
            chunk_size: Target chunk size in tokens.
            chunk_overlap: Overlap between chunks in tokens.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunk_size_chars = chunk_size * self.CHARS_PER_TOKEN
        self.chunk_overlap_chars = chunk_overlap * self.CHARS_PER_TOKEN

    def split_document(
        self, document: ParsedDocument, document_id: str
    ) -> ChunkResult:
        """Split a parsed document into chunks.

        Args:
            document: The parsed document to chunk.
            document_id: ID to associate with the document.

        Returns:
            ChunkResult containing all chunks.
        """
        chunks: list[ChunkMetadata] = []
        chunk_index = 0

        # Process each text block
        for block in document.text_blocks:
            block_chunks = self._split_block(
                block=block,
                document_id=document_id,
                start_chunk_index=chunk_index,
            )
            chunks.extend(block_chunks)
            chunk_index += len(block_chunks)

        # Handle very short documents
        if not chunks and document.text_blocks:
            # Create a single chunk from all text
            full_text = "\n\n".join(b.text for b in document.text_blocks)
            if full_text.strip():
                chunks.append(
                    ChunkMetadata(
                        document_id=document_id,
                        chunk_index=0,
                        text=full_text.strip(),
                        token_count=self._estimate_tokens(full_text),
                        page_number=document.text_blocks[0].page_number,
                        section_title=document.text_blocks[0].section_title,
                        start_char=0,
                        end_char=len(full_text),
                    )
                )

        return ChunkResult(document_id=document_id, chunks=chunks)

    def _split_block(
        self,
        block: TextBlock,
        document_id: str,
        start_chunk_index: int,
    ) -> list[ChunkMetadata]:
        """Split a single text block into chunks."""
        text = block.text.strip()

        if not text:
            return []

        # If block is small enough, return as single chunk
        if len(text) <= self.chunk_size_chars:
            return [
                ChunkMetadata(
                    document_id=document_id,
                    chunk_index=start_chunk_index,
                    text=text,
                    token_count=self._estimate_tokens(text),
                    page_number=block.page_number,
                    section_title=block.section_title,
                    start_char=block.start_char,
                    end_char=block.end_char,
                )
            ]

        # Split using recursive strategy
        raw_chunks = self._recursive_split(text)

        # Convert to ChunkMetadata
        chunks: list[ChunkMetadata] = []
        char_offset = block.start_char

        for i, chunk_text in enumerate(raw_chunks):
            # Prepend section context if available
            if block.section_title and i == 0:
                context_prefix = f"Section: {block.section_title}\n\n"
                chunk_text = context_prefix + chunk_text

            chunks.append(
                ChunkMetadata(
                    document_id=document_id,
                    chunk_index=start_chunk_index + i,
                    text=chunk_text,
                    token_count=self._estimate_tokens(chunk_text),
                    page_number=block.page_number,
                    section_title=block.section_title,
                    start_char=char_offset,
                    end_char=char_offset + len(chunk_text),
                )
            )
            char_offset += len(chunk_text)

        return chunks

    def _recursive_split(self, text: str) -> list[str]:
        """Recursively split text using paragraph -> sentence -> word hierarchy."""
        # Split hierarchy: paragraphs, sentences, words
        separators = [
            "\n\n",  # Paragraph breaks
            "\n",  # Line breaks
            ". ",  # Sentence endings
            "? ",
            "! ",
            "; ",
            ", ",  # Clause separators
            " ",  # Words
        ]

        return self._split_text_recursive(text, separators)

    def _split_text_recursive(
        self, text: str, separators: list[str]
    ) -> list[str]:
        """Split text recursively using the given separator hierarchy."""
        if not text.strip():
            return []

        # If text is within size, return it
        if len(text) <= self.chunk_size_chars:
            return [text.strip()]

        # If no separators left, split at character boundary
        if not separators:
            return self._split_by_chars(text)

        # Try current separator
        separator = separators[0]
        remaining_separators = separators[1:]

        # Split by current separator
        parts = text.split(separator)

        # If only one part (separator not found), try next separator
        if len(parts) == 1:
            return self._split_text_recursive(text, remaining_separators)

        # Merge small parts and split large ones
        chunks: list[str] = []
        current_chunk: list[str] = []
        current_length = 0

        for part in parts:
            part_length = len(part) + len(separator)

            if current_length + part_length <= self.chunk_size_chars:
                current_chunk.append(part)
                current_length += part_length
            else:
                # Save current chunk
                if current_chunk:
                    chunk_text = separator.join(current_chunk).strip()
                    if chunk_text:
                        chunks.append(chunk_text)

                # Handle the new part
                if len(part) <= self.chunk_size_chars:
                    current_chunk = [part]
                    current_length = len(part)
                else:
                    # Part is too large, recursively split it
                    sub_chunks = self._split_text_recursive(
                        part, remaining_separators
                    )
                    chunks.extend(sub_chunks)
                    current_chunk = []
                    current_length = 0

        # Don't forget the last chunk
        if current_chunk:
            chunk_text = separator.join(current_chunk).strip()
            if chunk_text:
                chunks.append(chunk_text)

        # Apply overlap
        chunks = self._apply_overlap(chunks)

        return chunks

    def _split_by_chars(self, text: str) -> list[str]:
        """Split text by character count as last resort."""
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size_chars
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end - self.chunk_overlap_chars

        return chunks

    def _apply_overlap(self, chunks: list[str]) -> list[str]:
        """Apply overlap between consecutive chunks."""
        if len(chunks) <= 1:
            return chunks

        overlapped: list[str] = []

        for i, chunk in enumerate(chunks):
            if i == 0:
                overlapped.append(chunk)
            else:
                # Get overlap from previous chunk
                prev_chunk = chunks[i - 1]
                overlap_text = self._get_overlap_text(prev_chunk)
                if overlap_text:
                    overlapped.append(f"{overlap_text} {chunk}")
                else:
                    overlapped.append(chunk)

        return overlapped

    def _get_overlap_text(self, text: str) -> str:
        """Get the overlap portion from the end of text."""
        if len(text) <= self.chunk_overlap_chars:
            return text

        # Try to find a good break point
        overlap_region = text[-self.chunk_overlap_chars:]

        # Find last sentence boundary
        for pattern in [". ", "? ", "! ", "; ", ", ", " "]:
            idx = overlap_region.find(pattern)
            if idx > 0:
                return overlap_region[idx + len(pattern) :].strip()

        return overlap_region.strip()

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count from text length."""
        return len(text) // self.CHARS_PER_TOKEN
