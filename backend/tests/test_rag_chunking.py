from itertools import pairwise

import pytest

from chesscoach_api.rag.chunking import DocumentChunk, split_text


def test_split_text_returns_chunks_with_metadata():
    text = "Le jeu d'échecs demande de comprendre les ouvertures et les principes stratégiques."

    chunks = split_text(
        text=text,
        title="Introduction aux ouvertures",
        source="https://example.org/openings",
        chunk_size=40,
        overlap=10,
    )

    assert len(chunks) > 1
    assert all(isinstance(chunk, DocumentChunk) for chunk in chunks)
    assert all(chunk.title == "Introduction aux ouvertures" for chunk in chunks)
    assert all(chunk.source == "https://example.org/openings" for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_split_text_respects_maximum_chunk_size():
    text = " ".join(["echecs"] * 100)

    chunks = split_text(
        text=text,
        title="Test",
        source="test",
        chunk_size=50,
        overlap=10,
    )

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 50 for chunk in chunks)


def test_split_text_preserves_overlap():
    text = " ".join(f"mot{i:03d}" for i in range(50))

    chunks = split_text(
        text=text,
        title="Test",
        source="test",
        chunk_size=50,
        overlap=10,
    )

    assert len(chunks) > 1

    for previous, current in pairwise(chunks):
        assert current.content.startswith(previous.content[-10:])


def test_split_text_preserves_paragraphs_and_normalizes_whitespace():
    chunks = split_text(
        text="  Les   ouvertures\n\nsont importantes.  ",
        title="Test",
        source="test",
    )

    assert len(chunks) == 1
    assert chunks[0].content == "Les ouvertures\n\nsont importantes."


def test_split_text_returns_empty_list_for_empty_text():
    assert split_text("", "Test", "test") == []
    assert split_text("   \n  ", "Test", "test") == []


def test_split_text_returns_single_chunk_for_short_text():
    chunks = split_text(
        text="L'ouverture italienne",
        title="Italienne",
        source="wikichess",
    )

    assert len(chunks) == 1
    assert chunks[0].content == "L'ouverture italienne"
    assert chunks[0].chunk_index == 0


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (-1, 0),
        (10, -1),
        (10, 10),
        (10, 11),
    ],
)
def test_split_text_rejects_invalid_chunk_parameters(chunk_size, overlap):
    with pytest.raises(ValueError):
        split_text(
            text="Un texte de test",
            title="Test",
            source="test",
            chunk_size=chunk_size,
            overlap=overlap,
        )


@pytest.mark.parametrize(
    ("title", "source"),
    [
        ("", "test"),
        ("   ", "test"),
        ("Test", ""),
        ("Test", "   "),
    ],
)
def test_split_text_rejects_missing_metadata(title, source):
    with pytest.raises(ValueError):
        split_text(
            text="Un texte de test",
            title=title,
            source=source,
        )


def test_split_text_handles_long_words_without_infinite_loop():
    text = "A" * 100

    chunks = split_text(
        text=text,
        title="Test",
        source="test",
        chunk_size=20,
        overlap=5,
    )

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 20 for chunk in chunks)
    assert "".join(chunk.content for chunk in chunks).startswith(text[:20])



def test_split_text_preserves_markdown_headings():
    text = "## Variante Najdorf\\n\\nLe coup ...a6 contrôle la case b5."

    chunks = split_text(
        text=text,
        title="Défense sicilienne",
        source="sicilian_defense.md",
    )

    assert len(chunks) == 1
    assert chunks[0].content.startswith("## Variante Najdorf")
    assert "contrôle la case b5" in chunks[0].content
