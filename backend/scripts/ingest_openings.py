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
OUTPUT_FIELDS = ["embedding", "content", "title", "source", "chunk_index"]


def load_markdown_documents():
    documents = []

    for path in sorted(DATA_DIRECTORY.glob("*.md")):
        if path.name == "SOURCES.md":
            continue

        text = path.read_text(encoding="utf-8")
        if not text.startswith("---\n"):
            raise ValueError(f"Missing YAML metadata in {path.name}")

        parts = text.split("---", 2)
        if len(parts) != 3:
            raise ValueError(f"Invalid YAML metadata in {path.name}")

        metadata = dict(
            re.findall(r'([a-z_]+):\s*"([^"]*)"', parts[1])
        )
        missing = [key for key in REQUIRED_METADATA if key not in metadata]
        if missing:
            raise ValueError(
                f"Missing metadata in {path.name}: {', '.join(missing)}"
            )

        content = parts[2].strip()
        if not content:
            raise ValueError(f"Empty document: {path.name}")

        documents.append({
            "filename": path.name,
            "title": metadata["title"],
            "opening": metadata["opening"],
            "eco": metadata["eco"],
            "category": metadata["category"],
            "source": f"{metadata['source']} ({path.name})",
            "language": metadata["language"],
            "content": content,
        })

    if not documents:
        raise RuntimeError("No opening documents found.")

    return documents


async def build_chunks(documents, embedding_service):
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
            chunks_to_insert.append({
                "embedding": embedding,
                "content": chunk.content,
                "title": chunk.title,
                "source": chunk.source,
                "chunk_index": chunk.chunk_index,
            })

    if not chunks_to_insert:
        raise RuntimeError("No chunks generated.")

    return chunks_to_insert


async def ingest(recreate=False, source=None):
    documents = load_markdown_documents()

    if source:
        documents = [
            document for document in documents
            if document["filename"] == source
        ]
        if not documents:
            raise ValueError(f"Unknown opening document: {source}")

    embedding_service = OllamaEmbeddingService()
    vector_store = None

    try:
        vector_store = MilvusVectorStore()
        collection_name = vector_store.COLLECTION_NAME
        collection_exists = vector_store.client.has_collection(collection_name)

        if source and not collection_exists:
            raise RuntimeError(
                "The Milvus collection does not exist; targeted update aborted."
            )

        if collection_exists and not recreate and not source:
            raise RuntimeError(
                "The Milvus collection already exists. "
                "Use --recreate for a full rebuild or --source for one document."
            )

        # Generate all embeddings before modifying the existing collection.
        chunks_to_insert = await build_chunks(documents, embedding_service)

        if source:
            target_source = documents[0]["source"]
            escaped_source = target_source.replace("\\", "\\\\").replace('"', '\\"')
            source_filter = f'source == "{escaped_source}"'

            old_chunks = vector_store.client.query(
                collection_name=collection_name,
                filter=source_filter,
                output_fields=OUTPUT_FIELDS,
                limit=16384,
            )

            print(
                f"Existing chunks for {source}: {len(old_chunks)}. "
                f"New chunks prepared: {len(chunks_to_insert)}."
            )

            if old_chunks:
                vector_store.client.delete(
                    collection_name=collection_name,
                    filter=source_filter,
                )

            try:
                inserted = vector_store.insert_chunks(chunks_to_insert)
                print(f"Inserted chunks: {inserted}")
            except Exception:
                print("Insertion failed. Restoring previous chunks...")
                if old_chunks:
                    vector_store.insert_chunks(old_chunks)
                    print("Previous chunks restored.")
                raise

        else:
            if collection_exists:
                print("Removing existing collection...")
                vector_store.client.drop_collection(collection_name)

            vector_store.create_collection()
            inserted = vector_store.insert_chunks(chunks_to_insert)
            print(f"Inserted chunks: {inserted}")

        print("Ingestion completed successfully.")

    finally:
        await embedding_service.aclose()
        if vector_store is not None:
            vector_store.close()


def main():
    parser = argparse.ArgumentParser(
        description="Ingest chess opening documents into Milvus."
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate the entire collection (destructive).",
    )
    parser.add_argument(
        "--source",
        type=str,
        help="Replace only one document, identified by filename.",
    )
    args = parser.parse_args()

    if args.recreate and args.source:
        parser.error("--recreate and --source cannot be used together.")

    asyncio.run(ingest(recreate=args.recreate, source=args.source))


if __name__ == "__main__":
    main()
