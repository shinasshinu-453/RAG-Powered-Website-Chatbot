"""
Text chunking using RecursiveCharacterTextSplitter.
"""
from typing import List, Dict
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP
from utils.helpers import setup_logger, content_hash

logger = setup_logger(__name__)


@dataclass
class Chunk:
    """A text chunk with metadata and unique ID."""
    text: str
    metadata: dict = field(default_factory=dict)
    chunk_id: str = ""

    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = content_hash(self.text)


def chunk_documents(
    documents: List,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[Chunk]:
    """
    Split documents into smaller chunks.

    Args:
        documents: List of Document objects (must have .text and .metadata).
        chunk_size: Max characters per chunk (default: config value).
        chunk_overlap: Overlap between chunks (default: config value).

    Returns:
        List of Chunk objects.
    """
    chunk_size = chunk_size or CHUNK_SIZE
    chunk_overlap = chunk_overlap or CHUNK_OVERLAP

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: List[Chunk] = []

    for doc in documents:
        texts = splitter.split_text(doc.text)

        for idx, text in enumerate(texts):
            chunk_metadata = {
                **doc.metadata,
                "chunk_index": idx,
                "total_chunks": len(texts),
            }
            chunk = Chunk(text=text, metadata=chunk_metadata)
            all_chunks.append(chunk)

    logger.info(
        f"Chunked {len(documents)} documents into {len(all_chunks)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap})"
    )
    return all_chunks
