"""
ChromaDB vector store management.
"""
import os
from typing import List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME
from processing.embedder import get_embedding_function
from utils.helpers import setup_logger

logger = setup_logger(__name__)

# Module-level client cache
_client_cache = {}


def _get_client(persist_dir: str = None) -> chromadb.ClientAPI:
    """Get or create a persistent ChromaDB client."""
    persist_dir = persist_dir or CHROMA_PERSIST_DIR

    if persist_dir not in _client_cache:
        os.makedirs(persist_dir, exist_ok=True)
        _client_cache[persist_dir] = chromadb.PersistentClient(path=persist_dir)
        logger.info(f"ChromaDB client initialized at: {persist_dir}")

    return _client_cache[persist_dir]


def get_or_create_collection(name: str = None, persist_dir: str = None):
    """Get or create a ChromaDB collection with the embedding function."""
    name = name or CHROMA_COLLECTION_NAME
    client = _get_client(persist_dir)
    embedding_fn = get_embedding_function()

    collection = client.get_or_create_collection(
        name=name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )
    logger.info(f"Collection '{name}' ready ({collection.count()} items)")
    return collection


def add_chunks(collection, chunks: List, batch_size: int = 100) -> int:
    """
    Add chunks to a ChromaDB collection with deduplication.

    Args:
        collection: ChromaDB collection.
        chunks: List of Chunk objects with .text, .metadata, .chunk_id.
        batch_size: Number of chunks to upsert at once.

    Returns:
        Number of chunks added.
    """
    if not chunks:
        return 0

    # Deduplicate chunks by chunk_id (text-based hash can collide for
    # repeated page sections like headers/footers/nav bars)
    seen_ids = set()
    unique_chunks = []
    for c in chunks:
        if c.chunk_id not in seen_ids:
            seen_ids.add(c.chunk_id)
            unique_chunks.append(c)

    if len(unique_chunks) < len(chunks):
        logger.info(
            f"Removed {len(chunks) - len(unique_chunks)} duplicate chunks"
        )

    added = 0
    for i in range(0, len(unique_chunks), batch_size):
        batch = unique_chunks[i : i + batch_size]

        ids = [c.chunk_id for c in batch]
        documents = [c.text for c in batch]
        metadatas = [c.metadata for c in batch]

        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        added += len(batch)

    logger.info(f"Upserted {added} chunks into collection '{collection.name}'")
    return added


def clear_collection(name: str = None, persist_dir: str = None):
    """Delete and recreate a collection."""
    name = name or CHROMA_COLLECTION_NAME
    client = _get_client(persist_dir)

    try:
        client.delete_collection(name)
        logger.info(f"Deleted collection '{name}'")
    except Exception:
        pass

    return get_or_create_collection(name, persist_dir)


def get_collection_sources(name: str = None, persist_dir: str = None) -> List[dict]:
    """Return a list of unique sources in the collection."""
    name = name or CHROMA_COLLECTION_NAME
    client = _get_client(persist_dir)

    try:
        collection = client.get_collection(name=name, embedding_function=get_embedding_function())
    except Exception:
        return []

    if collection.count() == 0:
        return []

    # Get all metadata
    results = collection.get(include=["metadatas"])
    metadatas = results.get("metadatas", [])

    # Deduplicate sources
    seen = set()
    sources = []
    for meta in metadatas:
        source_key = meta.get("source_url") or meta.get("source_file", "unknown")
        if source_key not in seen:
            seen.add(source_key)
            sources.append({
                "source": source_key,
                "type": meta.get("source_type", "unknown"),
                "title": meta.get("title", source_key),
            })

    return sources
