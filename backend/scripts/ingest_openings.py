"""Load chess opening documents into the Milvus knowledge collection."""

import argparse
import asyncio
import re
from pathlib import Path

from chesscoach_api.rag.chunking import split_text
from chesscoach_api.rag.embeddings import OllamaEmbeddingService
from chesscoach_api.rag.vector_store import MilvusVectorStore

DATA_DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "openings"
REQUIRED_METADATA = ("title", "opening", "eco", "category", "source", "language")


def load_markdown_documents() -> list[dict[str, str]]:
    """Read Markdown documents and extract their YAML-like front matter."""
    documents = []

    for path in sorted(DATA_DIRECTORY.glob("*.md")):
        if path.name == "SOURCES.md":
            continue

        text = path.read_text(encoding="utf-8")

        if not text.startswith("---\n"):
            raise ValueError(f"Front matter missing in {path.name}")

        parts = text.split("---", 2)
        if len(parts) != 3:
            raise ValueError(f"Invalid front matter in {path.name}")

        metadata: dict[str, str] = {}

        for line in parts[1].splitlines():
            match = re.fullmatch(r'([a-z_]+):\s*"([^"]*)"', line.strip())
            if match:
                metadata[match.group(1)] = match.group(2)

        missing = [key for key in REQUIRED_METADATA if not metadata.get(key)]
        if missing:
            raise ValueError(f"Missing metadata in {path.name}: {', '.join(missing)}")

        content = parts[2].strip()
        if not content:
            raise ValueError(f"Empty document: {path.name}")

        documents.append(
            {
                "filename": path.name,
                "title": metadata["title"],
                "opening": metadata["opening"],
                "eco": metadata["eco"],
                "category": metadata["category"],
                "source": f"{metadata['source']} ({path.name})",
                "language": metadata["language"],
                "content": content,
            }
        )

    if not documents:
        raise RuntimeError(f"No Markdown documents found in {DATA_DIRECTORY}")

    return documents


async def ingest(recreate: bool) -> None:
    """Chunk documents, generate embeddings and insert them into Milvus."""
    documents = load_markdown_documents()
    embedding_service = OllamaEmbeddingService()
    vector_store = None

    try:
        vector_store = MilvusVectorStore()
        collection_exists = vector_store.client.has_collection(
            vector_store.COLLECTION_NAME
        )

        if collection_exists and not recreate:
            raise RuntimeError(
                "The Milvus collection already exists. "
                "Use --recreate to rebuild it explicitly."
            )

        if collection_exists:
            print("Removing the existing Milvus collection...")
            vector_store.client.drop_collection(vector_store.COLLECTION_NAME)

        vector_store.create_collection()

        chunks_to_insert = []

        for document in documents:
            chunks = split_text(
                text=document["content"],
                title=document["title"],
                source=document["source"],
                chunk_size=1000,
                overlap=150,
            )

            print(f"{document['filename']}: {len(chunks)} chunks")

            for chunk in chunks:
                embedding = await embedding_service.embed(chunk.content)

                chunks_to_insert.append(
                    {
                        "embedding": embedding,
                        "content": chunk.content,
                        "title": chunk.title,
                        "source": chunk.source,
                        "chunk_index": chunk.chunk_index,
                    }
                )

        inserted = vector_store.insert_chunks(chunks_to_insert)

        print()
        print(f"Documents processed: {len(documents)}")
        print(f"Chunks generated: {len(chunks_to_insert)}")
        print(f"Vectors inserted into Milvus: {inserted}")

    finally:
        await embedding_service.aclose()
        if vector_store is not None:
            vector_store.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest chess opening documents into Milvus."
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and rebuild the existing Milvus collection.",
    )
    args = parser.parse_args()

    asyncio.run(ingest(recreate=args.recreate))


if __name__ == "__main__":
    main()
