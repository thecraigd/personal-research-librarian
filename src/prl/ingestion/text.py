"""Plain text document parser."""

from pathlib import Path

from prl.ingestion.base import BaseParser, ParsedDocument, TextBlock


class TextParser(BaseParser):
    """Parser for plain text documents."""

    def parse(self, file_path: Path) -> ParsedDocument:
        """Parse a plain text file."""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Create a single text block for plain text
        text_blocks = [
            TextBlock(
                text=content.strip(),
                start_char=0,
                end_char=len(content.strip()),
            )
        ] if content.strip() else []

        title = file_path.stem.replace("-", " ").replace("_", " ").title()

        return ParsedDocument(
            source_path=str(file_path.absolute()),
            filename=file_path.name,
            file_type="txt",
            title=title,
            text_blocks=text_blocks,
            created_at=self._get_created_time(file_path),
            hash=self._compute_hash(file_path),
            page_count=1,
            word_count=self._count_words(content),
        )
