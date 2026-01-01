"""Markdown document parser."""

from pathlib import Path
from typing import Optional
import frontmatter

from prl.ingestion.base import BaseParser, ParsedDocument, TextBlock


class MarkdownParser(BaseParser):
    """Parser for Markdown documents with YAML frontmatter support."""

    def parse(self, file_path: Path) -> ParsedDocument:
        """Parse a Markdown file and extract text with structure."""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Parse frontmatter
        post = frontmatter.loads(content)
        metadata = post.metadata
        body = post.content

        # Extract title from frontmatter or content
        title = metadata.get("title", self._extract_title_from_content(body, file_path))

        # Extract tags from frontmatter
        tags = metadata.get("tags", [])
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",")]

        # Parse content into text blocks by sections
        text_blocks = self._parse_sections(body)

        return ParsedDocument(
            source_path=str(file_path.absolute()),
            filename=file_path.name,
            file_type="md",
            title=title,
            text_blocks=text_blocks,
            created_at=self._get_created_time(file_path),
            hash=self._compute_hash(file_path),
            page_count=1,
            word_count=self._count_words(body),
            tags=tags,
        )

    def _extract_title_from_content(self, content: str, file_path: Path) -> str:
        """Extract title from first header or filename."""
        lines = content.split("\n")
        for line in lines:
            line = line.strip()
            if line.startswith("# ") and not line.startswith("## "):
                return line[2:].strip()

        return file_path.stem.replace("-", " ").replace("_", " ").title()

    def _parse_sections(self, content: str) -> list[TextBlock]:
        """Parse markdown content into sections based on headers."""
        lines = content.split("\n")
        text_blocks: list[TextBlock] = []

        current_section: Optional[str] = None
        current_text: list[str] = []
        char_offset = 0

        for line in lines:
            stripped = line.strip()

            # Check for headers
            if stripped.startswith("#"):
                # Save previous section if exists
                if current_text:
                    block_text = "\n".join(current_text).strip()
                    if block_text:
                        text_blocks.append(
                            TextBlock(
                                text=block_text,
                                section_title=current_section,
                                start_char=char_offset,
                                end_char=char_offset + len(block_text),
                            )
                        )
                        char_offset += len(block_text) + 2

                # Extract header level and text
                header_match = stripped.lstrip("#").strip()
                current_section = header_match
                current_text = [stripped]  # Include header in the text
            else:
                current_text.append(line)

        # Save final section
        if current_text:
            block_text = "\n".join(current_text).strip()
            if block_text:
                text_blocks.append(
                    TextBlock(
                        text=block_text,
                        section_title=current_section,
                        start_char=char_offset,
                        end_char=char_offset + len(block_text),
                    )
                )

        # If no sections found, create a single block
        if not text_blocks and content.strip():
            text_blocks.append(
                TextBlock(
                    text=content.strip(),
                    start_char=0,
                    end_char=len(content.strip()),
                )
            )

        return text_blocks
