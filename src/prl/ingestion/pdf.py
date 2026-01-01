"""PDF document parser using PyMuPDF."""

from pathlib import Path
from typing import Optional
import fitz  # PyMuPDF

from prl.ingestion.base import BaseParser, ParsedDocument, TextBlock


class PDFParser(BaseParser):
    """Parser for PDF documents using PyMuPDF."""

    def parse(self, file_path: Path) -> ParsedDocument:
        """Parse a PDF file and extract text with structure."""
        text_blocks: list[TextBlock] = []
        current_section: Optional[str] = None
        char_offset = 0
        page_count = 0

        with fitz.open(file_path) as doc:
            page_count = doc.page_count

            for page_num in range(page_count):
                page = doc[page_num]
                blocks = page.get_text("dict")["blocks"]

                # Collect all text spans with their font sizes for header detection
                page_spans: list[tuple[str, float, dict]] = []

                for block in blocks:
                    if block.get("type") == 0:  # Text block
                        for line in block.get("lines", []):
                            for span in line.get("spans", []):
                                text = span.get("text", "").strip()
                                if text:
                                    font_size = span.get("size", 12)
                                    page_spans.append((text, font_size, span))

                # Calculate median font size to detect headers
                if page_spans:
                    sizes = sorted(s[1] for s in page_spans)
                    median_size = sizes[len(sizes) // 2]

                    # Process spans and detect headers
                    page_text_parts: list[str] = []

                    for text, font_size, span in page_spans:
                        # Header detection: text significantly larger than median
                        if font_size > median_size * 1.3 and len(text) < 100:
                            current_section = text
                            page_text_parts.append(f"\n## {text}\n")
                        else:
                            page_text_parts.append(text)

                    page_text = " ".join(page_text_parts)
                    page_text = self._clean_text(page_text)

                    if page_text.strip():
                        text_blocks.append(
                            TextBlock(
                                text=page_text,
                                page_number=page_num + 1,
                                section_title=current_section,
                                start_char=char_offset,
                                end_char=char_offset + len(page_text),
                            )
                        )
                        char_offset += len(page_text) + 2  # +2 for paragraph separator

        full_text = "\n\n".join(block.text for block in text_blocks)
        title = self._extract_title(file_path, text_blocks)

        return ParsedDocument(
            source_path=str(file_path.absolute()),
            filename=file_path.name,
            file_type="pdf",
            title=title,
            text_blocks=text_blocks,
            created_at=self._get_created_time(file_path),
            hash=self._compute_hash(file_path),
            page_count=page_count,
            word_count=self._count_words(full_text),
        )

    def _clean_text(self, text: str) -> str:
        """Clean extracted text."""
        # Remove excessive whitespace
        lines = text.split("\n")
        cleaned_lines = []
        for line in lines:
            line = " ".join(line.split())  # Normalize whitespace
            if line:
                cleaned_lines.append(line)
        return "\n".join(cleaned_lines)

    def _extract_title(
        self, file_path: Path, text_blocks: list[TextBlock]
    ) -> str:
        """Extract title from PDF or use filename."""
        # Try to find a title from the first few blocks
        for block in text_blocks[:3]:
            lines = block.text.split("\n")
            for line in lines:
                line = line.strip()
                # Look for markdown-style headers we added
                if line.startswith("## "):
                    return line[3:].strip()
                # Or short first lines that look like titles
                if len(line) > 5 and len(line) < 100:
                    return line

        # Fall back to filename without extension
        return file_path.stem.replace("-", " ").replace("_", " ").title()
