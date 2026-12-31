"""Text chunking utilities for the ChessCoach AI RAG pipeline."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentChunk:
    content: str
    title: str
    source: str
    chunk_index: int


def _normalize(text: str) -> str:
    """Normalize whitespace while preserving Markdown paragraph boundaries."""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(lines).strip()


def _split_long_block(
    block: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Split a long block while retaining a small overlap between fragments."""
    chunks: list[str] = []
    start = 0

    while start < len(block):
        end = min(start + chunk_size, len(block))

        if end < len(block):
            boundary = block.rfind(" ", start + overlap, end)
            if boundary > start + overlap:
                end = boundary

        content = block[start:end].strip()
        if content:
            chunks.append(content)

        if end >= len(block):
            break

        next_start = end - overlap
        if next_start <= start:
            raise RuntimeError("Chunk splitting did not advance.")

        start = next_start

    return chunks


def _markdown_blocks(text: str) -> list[str]:
    """Build Markdown blocks with their complete heading hierarchy."""
    raw_blocks = [
        block.strip()
        for block in re.split(r"\n[ \t]*\n+", text)
        if block.strip()
    ]

    heading_stack: list[tuple[int, str]] = []
    blocks: list[str] = []

    for raw_block in raw_blocks:
        lines = raw_block.splitlines()
        content_lines: list[str] = []

        for line in lines:
            match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)

            if match:
                level = len(match.group(1))
                heading = line.strip()
                heading_stack = [
                    item for item in heading_stack if item[0] < level
                ]
                heading_stack.append((level, heading))
            else:
                content_lines.append(line)

        content = "\n".join(content_lines).strip()
        if not content:
            continue

        context = "\n".join(
            heading for _, heading in heading_stack
        )
        block = f"{context}\n\n{content}" if context else content
        blocks.append(block)

    return blocks


def split_text(
    text: str,
    title: str,
    source: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Split a document into chunks, preserving Markdown section context."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text must be a non-empty string.")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Title must be a non-empty string.")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Source must be a non-empty string.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    normalized_text = _normalize(text)
    has_markdown = bool(
        re.search(r"^#{1,6}\s+", normalized_text, flags=re.MULTILINE)
    )

    if not has_markdown:
        contents = _split_long_block(
            normalized_text,
            chunk_size,
            overlap,
        )
    else:
        expanded_blocks: list[str] = []

        for block in _markdown_blocks(normalized_text):
            if len(block) <= chunk_size:
                expanded_blocks.append(block)
                continue

            expanded_blocks.extend(
                _split_long_block(block, chunk_size, overlap)
            )

        contents: list[str] = []
        current: list[str] = []

        for block in expanded_blocks:
            candidate = "\n\n".join(current + [block])

            if current and len(candidate) > chunk_size:
                contents.append("\n\n".join(current))
                current = []

            current.append(block)

        if current:
            contents.append("\n\n".join(current))

    return [
        DocumentChunk(
            content=content,
            title=title,
            source=source,
            chunk_index=index,
        )
        for index, content in enumerate(contents)
        if content.strip()
    ]
