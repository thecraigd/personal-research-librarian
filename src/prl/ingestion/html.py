"""HTML document parser using BeautifulSoup."""

from pathlib import Path
from typing import Optional
from bs4 import BeautifulSoup

from prl.ingestion.base import BaseParser, ParsedDocument, TextBlock


class HTMLParser(BaseParser):
    """Parser for HTML documents using BeautifulSoup."""

    def parse(self, file_path: Path) -> ParsedDocument:
        """Parse an HTML file and extract text content."""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        soup = BeautifulSoup(content, "html.parser")

        # Remove script and style elements
        for element in soup(["script", "style", "nav", "footer", "header"]):
            element.decompose()

        # Extract title
        title = self._extract_title(soup, file_path)

        # Extract text blocks
        text_blocks = self._extract_text_blocks(soup)

        full_text = "\n\n".join(block.text for block in text_blocks)

        return ParsedDocument(
            source_path=str(file_path.absolute()),
            filename=file_path.name,
            file_type="html",
            title=title,
            text_blocks=text_blocks,
            created_at=self._get_created_time(file_path),
            hash=self._compute_hash(file_path),
            page_count=1,
            word_count=self._count_words(full_text),
        )

    def _extract_title(self, soup: BeautifulSoup, file_path: Path) -> str:
        """Extract title from HTML."""
        # Try <title> tag
        if soup.title and soup.title.string:
            return soup.title.string.strip()

        # Try <h1> tag
        h1 = soup.find("h1")
        if h1:
            return h1.get_text().strip()

        # Fall back to filename
        return file_path.stem.replace("-", " ").replace("_", " ").title()

    def _extract_text_blocks(self, soup: BeautifulSoup) -> list[TextBlock]:
        """Extract text blocks from HTML, organized by sections."""
        text_blocks: list[TextBlock] = []
        current_section: Optional[str] = None
        char_offset = 0

        # Find main content area
        main_content = soup.find("main") or soup.find("article") or soup.body or soup

        # Process headers and their following content
        for element in main_content.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "div", "li"]):
            if element.name in ["h1", "h2", "h3", "h4", "h5", "h6"]:
                current_section = element.get_text().strip()
            else:
                text = element.get_text().strip()
                text = " ".join(text.split())  # Normalize whitespace

                if text and len(text) > 10:  # Skip very short fragments
                    text_blocks.append(
                        TextBlock(
                            text=text,
                            section_title=current_section,
                            start_char=char_offset,
                            end_char=char_offset + len(text),
                        )
                    )
                    char_offset += len(text) + 2

        # If we couldn't find structured content, get all text
        if not text_blocks:
            all_text = soup.get_text()
            all_text = "\n".join(
                line.strip() for line in all_text.split("\n") if line.strip()
            )
            if all_text:
                text_blocks.append(
                    TextBlock(
                        text=all_text,
                        start_char=0,
                        end_char=len(all_text),
                    )
                )

        return text_blocks
