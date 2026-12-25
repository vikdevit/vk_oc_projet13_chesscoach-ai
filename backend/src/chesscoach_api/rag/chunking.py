"""Text chunking utilities for the ChessCoach AI RAG pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentChunk:
    """A text fragment with its source metadata."""

    content: str
    title: str
    source: str
    chunk_index: int


def split_text(
    text: str,
    title: str,
    source: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Split an article into overlapping chunks.

    Args:
        text: Full article text.
        title: Article title.
        source: Original article URL or identifier.
        chunk_size: Maximum number of characters per chunk.
        overlap: Number of characters shared between consecutive chunks.

    Returns:
        An ordered list of document chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    if not title.strip():
        raise ValueError("title must not be empty")

    if not source.strip():
        raise ValueError("source must not be empty")

    normalized_text = " ".join(text.split())

    if not normalized_text:
        return []

    chunks: list[DocumentChunk] = []
    start = 0

    while start < len(normalized_text):
        end = min(start + chunk_size, len(normalized_text))

        if end < len(normalized_text):
            boundary = normalized_text.rfind(" ", start, end)

            if boundary > start + overlap:
                end = boundary

        content = normalized_text[start:end].strip()

        if content:
            chunks.append(
                DocumentChunk(
                    content=content,
                    title=title.strip(),
                    source=source.strip(),
                    chunk_index=len(chunks),
                )
            )

        if end >= len(normalized_text):
            break

        next_start = end - overlap

        if next_start <= start:
            raise RuntimeError("Chunking failed to advance")

        start = next_start

    return chunks
