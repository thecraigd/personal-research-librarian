"""Document ingestion module for PRL."""

from prl.ingestion.base import BaseParser, ParsedDocument
from prl.ingestion.pdf import PDFParser
from prl.ingestion.markdown import MarkdownParser
from prl.ingestion.html import HTMLParser
from prl.ingestion.text import TextParser

__all__ = [
    "BaseParser",
    "ParsedDocument",
    "PDFParser",
    "MarkdownParser",
    "HTMLParser",
    "TextParser",
    "get_parser",
]


def get_parser(file_path: str) -> BaseParser:
    """Get the appropriate parser for a file based on its extension."""
    ext = file_path.lower().split(".")[-1] if "." in file_path else ""

    parsers = {
        "pdf": PDFParser,
        "md": MarkdownParser,
        "markdown": MarkdownParser,
        "html": HTMLParser,
        "htm": HTMLParser,
        "txt": TextParser,
        "text": TextParser,
    }

    parser_class = parsers.get(ext, TextParser)
    return parser_class()
