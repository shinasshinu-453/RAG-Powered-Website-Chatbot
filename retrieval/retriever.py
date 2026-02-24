"""
Semantic search retrieval from ChromaDB.
"""
from typing import List
from dataclasses import dataclass, field

from config import TOP_K_RESULTS
from utils.helpers import setup_logger

logger = setup_logger(__name__)


@dataclass
class RetrievalResult:
    """A single retrieval result with text, score, and metadata."""
    text: str
    score: float
    metadata: dict = field(default_factory=dict)


def retrieve(query: str, collection, top_k: int = None) -> List[RetrievalResult]:
    """
    Retrieve the most relevant chunks for a query.

    Args:
        query: The user's question.
        collection: ChromaDB collection to search.
        top_k: Number of results to return.

    Returns:
        List of RetrievalResult ranked by relevance.
    """
    top_k = top_k or TOP_K_RESULTS

    if collection.count() == 0:
        logger.warning("Collection is empty — nothing to retrieve.")
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    retrieval_results: List[RetrievalResult] = []

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(documents, metadatas, distances):
        # ChromaDB cosine distance → similarity score (1 - distance)
        similarity = round(1 - dist, 4)
        retrieval_results.append(
            RetrievalResult(text=doc, score=similarity, metadata=meta)
        )

    logger.info(
        f"Retrieved {len(retrieval_results)} results for query: "
        f"'{query[:60]}...' (top score: {retrieval_results[0].score if retrieval_results else 'N/A'})"
    )
    return retrieval_results
