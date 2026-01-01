"""Base parser interface for document ingestion."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import hashlib
from datetime import datetime


@dataclass
class TextBlock:
    """A block of text from a document."""

    text: str
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    start_char: int = 0
    end_char: int = 0


@dataclass
class ParsedDocument:
    """Result of parsing a document."""

    source_path: str
    filename: str
    file_type: str
    title: str
    text_blocks: list[TextBlock]
    created_at: datetime
    hash: str
    page_count: int = 0
    word_count: int = 0
    tags: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        """Get the full text of the document."""
        return "\n\n".join(block.text for block in self.text_blocks)


class BaseParser(ABC):
    """Abstract base class for document parsers."""

    @abstractmethod
    def parse(self, file_path: Path) -> ParsedDocument:
        """Parse a document and return structured content.

        Args:
            file_path: Path to the file to parse.

        Returns:
            ParsedDocument containing the parsed content and metadata.
        """
        pass

    def _compute_hash(self, file_path: Path) -> str:
        """Compute SHA-256 hash of file contents."""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def _get_created_time(self, file_path: Path) -> datetime:
        """Get file creation time."""
        stat = file_path.stat()
        # Use ctime on Unix (metadata change time) or creation time on Windows
        return datetime.fromtimestamp(stat.st_ctime)

    def _count_words(self, text: str) -> int:
        """Count words in text."""
        return len(text.split())
