"""
Answer generation using Groq API with source citation.
Groq is free — get your key at https://console.groq.com
"""
import traceback
from typing import List, Dict, Any

from groq import Groq, AuthenticationError, RateLimitError

from config import GROQ_API_KEY, GROQ_MODEL_NAME, MAX_OUTPUT_TOKENS
from utils.helpers import setup_logger

logger = setup_logger(__name__)

# Module-level client cache
_client = None


def _get_client() -> Groq:
    """Return a cached Groq client."""
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is not set in your .env file. "
                "Get a free key at https://console.groq.com"
            )
        _client = Groq(api_key=GROQ_API_KEY)
        logger.info(f"Groq client initialized with model '{GROQ_MODEL_NAME}'.")
    return _client


def _build_messages(query: str, chunks: List) -> list:
    """Build chat messages with numbered context chunks."""
    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.metadata.get("source_url") or chunk.metadata.get("source_file", "unknown")
        context_parts.append(f"[{i}] {chunk.text}\n(Source: {source})")

    context = "\n\n".join(context_parts)

    system_msg = (
        "You are a helpful RAG (Retrieval-Augmented Generation) assistant. "
        "Answer the user's question based ONLY on the provided context below. "
        "If the context doesn't contain enough information, say so honestly. "
        "Cite your sources using the numbers in brackets like [1], [2], etc. "
        "Give a detailed, well-structured answer."
    )
    user_msg = f"Context:\n{context}\n\nQuestion: {query}"

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def _extract_sources(chunks: List) -> List[Dict[str, Any]]:
    """Extract unique source references from the retrieved chunks."""
    sources = []
    seen = set()

    for i, chunk in enumerate(chunks, start=1):
        source_url = chunk.metadata.get("source_url", "")
        source_file = chunk.metadata.get("source_file", "")
        source_key = source_url or source_file

        if source_key and source_key not in seen:
            seen.add(source_key)
            sources.append({
                "index": i,
                "source": source_key,
                "type": chunk.metadata.get("source_type", "unknown"),
                "title": chunk.metadata.get("title", source_key),
                "page": chunk.metadata.get("page_number"),
                "relevance_score": getattr(chunk, "score", None),
            })

    return sources


def generate_answer(query: str, retrieved_chunks: List) -> Dict[str, Any]:
    """
    Generate an answer with source citations using Groq.

    Args:
        query: The user's question.
        retrieved_chunks: List of RetrievalResult objects.

    Returns:
        Dict with 'answer' and 'sources' keys.
    """
    if not retrieved_chunks:
        return {
            "answer": (
                "I don't have enough information to answer that question. "
                "Please add some documents or URLs first."
            ),
            "sources": [],
        }

    messages = _build_messages(query, retrieved_chunks)

    try:
        client = _get_client()
        completion = client.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=messages,
            max_tokens=MAX_OUTPUT_TOKENS,
            temperature=0.3,
        )
        answer = completion.choices[0].message.content.strip()
        if not answer:
            answer = "I couldn't generate a meaningful answer from the available context."

    except AuthenticationError:
        answer = (
            "⚠️ Invalid Groq API key. "
            "Please check your GROQ_API_KEY in the .env file. "
            "Get a free key at https://console.groq.com"
        )
    except RateLimitError:
        answer = (
            "⚠️ Groq rate limit reached. "
            "Please wait a moment and try again. "
            "Free tier allows 14,400 requests/day."
        )
    except Exception as e:
        logger.error(f"Groq generation failed: {e}")
        logger.error(traceback.format_exc())
        answer = f"⚠️ Generation error: {str(e)}"

    sources = _extract_sources(retrieved_chunks)

    return {
        "answer": answer,
        "sources": sources,
    }
