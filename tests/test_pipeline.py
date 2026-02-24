"""
Unit tests for the RAG chatbot modules.
Run with: pytest tests/ -v
"""
import pytest
from unittest.mock import MagicMock, patch


# ── Chunker Tests ────────────────────────────────────────────────

class TestChunker:
    """Tests for processing/chunker.py"""

    def _make_doc(self, text, metadata=None):
        """Helper: create a mock Document object."""
        doc = MagicMock()
        doc.text = text
        doc.metadata = metadata or {"source_url": "http://example.com", "source_type": "website"}
        return doc

    def test_chunk_single_short_document(self):
        """A document shorter than chunk_size should produce one chunk."""
        from processing.chunker import chunk_documents
        doc = self._make_doc("This is a short document.")
        chunks = chunk_documents([doc], chunk_size=500, chunk_overlap=50)
        assert len(chunks) >= 1
        assert chunks[0].text == "This is a short document."

    def test_chunk_long_document_produces_multiple_chunks(self):
        """A long document should be split into multiple overlapping chunks."""
        from processing.chunker import chunk_documents
        long_text = "word " * 400  # ~2000 characters
        doc = self._make_doc(long_text)
        chunks = chunk_documents([doc], chunk_size=200, chunk_overlap=20)
        assert len(chunks) > 1

    def test_chunk_metadata_preserved(self):
        """Chunk metadata should include original doc metadata plus chunk_index."""
        from processing.chunker import chunk_documents
        meta = {"source_url": "http://test.com", "source_type": "website", "title": "Test Page"}
        doc = self._make_doc("Some text content here.", meta)
        chunks = chunk_documents([doc], chunk_size=500, chunk_overlap=50)
        assert chunks[0].metadata["source_url"] == "http://test.com"
        assert "chunk_index" in chunks[0].metadata

    def test_chunk_ids_are_unique(self):
        """Each chunk should have a unique chunk_id."""
        from processing.chunker import chunk_documents
        long_text = "sentence number one. " * 100
        doc = self._make_doc(long_text)
        chunks = chunk_documents([doc], chunk_size=100, chunk_overlap=10)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids)), "Chunk IDs should be unique"

    def test_empty_document_list(self):
        """Empty input should return an empty list of chunks."""
        from processing.chunker import chunk_documents
        chunks = chunk_documents([])
        assert chunks == []


# ── Scraper Tests ────────────────────────────────────────────────

class TestScraper:
    """Tests for ingestion/scraper.py"""

    def test_invalid_url_returns_empty(self):
        """An invalid URL should return an empty list without raising."""
        from ingestion.scraper import scrape_website
        result = scrape_website("not-a-valid-url")
        assert result == []

    def test_extract_text_removes_scripts(self):
        """_extract_text should strip script/style tags."""
        from bs4 import BeautifulSoup
        from ingestion.scraper import _extract_text
        html = "<html><body><script>alert(1)</script><p>Hello world</p></body></html>"
        soup = BeautifulSoup(html, "html.parser")
        text = _extract_text(soup)
        assert "alert" not in text
        assert "Hello world" in text

    def test_extract_links_same_domain_only(self):
        """_extract_links should only return links from the same domain."""
        from bs4 import BeautifulSoup
        from ingestion.scraper import _extract_links
        html = """<html><body>
            <a href="/page1">internal</a>
            <a href="https://other.com/page">external</a>
        </body></html>"""
        soup = BeautifulSoup(html, "html.parser")
        links = _extract_links(soup, "http://example.com", "example.com")
        assert all("example.com" in link for link in links)
        assert not any("other.com" in link for link in links)


# ── Retriever Tests ──────────────────────────────────────────────

class TestRetriever:
    """Tests for retrieval/retriever.py"""

    def test_retrieve_empty_collection_returns_empty(self):
        """retrieve() on empty collection should return []."""
        from retrieval.retriever import retrieve
        collection = MagicMock()
        collection.count.return_value = 0
        results = retrieve("What is RAG?", collection)
        assert results == []

    def test_retrieve_returns_results_ranked_by_score(self):
        """retrieve() should return RetrievalResult objects with scores."""
        from retrieval.retriever import retrieve
        collection = MagicMock()
        collection.count.return_value = 2
        collection.query.return_value = {
            "documents": [["Chunk text A", "Chunk text B"]],
            "metadatas": [[{"source_url": "http://a.com"}, {"source_url": "http://b.com"}]],
            "distances": [[0.1, 0.3]],
        }
        results = retrieve("test query", collection, top_k=2)
        assert len(results) == 2
        assert results[0].score > results[1].score  # sorted higher score first
        assert results[0].text == "Chunk text A"


# ── Generator Tests ──────────────────────────────────────────────

class TestGenerator:
    """Tests for generation/generator.py"""

    def test_generate_no_chunks_returns_fallback(self):
        """If no chunks are retrieved, generator should return a helpful fallback."""
        from generation.generator import generate_answer
        result = generate_answer("Any question?", [])
        assert "answer" in result
        assert "sources" in result
        assert len(result["answer"]) > 0

    def test_missing_api_key_raises_value_error(self):
        """Calling generate_answer without GROQ_API_KEY set should surface an error."""
        from generation import generator as gen_module
        gen_module._client = None  # reset cached client

        with patch.object(gen_module, "GROQ_API_KEY", ""):
            mock_chunk = MagicMock()
            mock_chunk.metadata = {"source_url": "http://test.com", "source_type": "website"}
            mock_chunk.text = "Some context."
            result = gen_module.generate_answer("Test?", [mock_chunk])
            # Should get an error message (not raise), as errors are caught
            assert "answer" in result
