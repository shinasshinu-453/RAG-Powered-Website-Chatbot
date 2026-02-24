"""
Embedding generation using sentence-transformers, compatible with ChromaDB.
"""
from typing import List

from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL_NAME
from utils.helpers import setup_logger

logger = setup_logger(__name__)

# Module-level cache for the model (loaded once)
_model_cache = {}


class SentenceTransformerEmbedding(EmbeddingFunction):
    """ChromaDB-compatible embedding function using sentence-transformers."""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or EMBEDDING_MODEL_NAME

    def _get_model(self) -> SentenceTransformer:
        if self.model_name not in _model_cache:
            logger.info(f"Loading embedding model: {self.model_name}")
            _model_cache[self.model_name] = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded.")
        return _model_cache[self.model_name]

    def __call__(self, input: Documents) -> Embeddings:
        """Encode a list of texts into embeddings."""
        model = self._get_model()
        embeddings = model.encode(input, show_progress_bar=False, batch_size=32)
        return embeddings.tolist()


def get_embedding_function(model_name: str = None) -> SentenceTransformerEmbedding:
    """Return a ChromaDB-compatible embedding function."""
    return SentenceTransformerEmbedding(model_name)
