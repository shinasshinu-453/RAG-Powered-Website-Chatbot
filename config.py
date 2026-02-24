"""
Central configuration for the RAG chatbot.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── Embedding Model ──────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# ── LLM (Groq API — free at https://console.groq.com) ───────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_NAME = "llama-3.1-8b-instant"   # fast & free on Groq
MAX_OUTPUT_TOKENS = 1024

# ── Chunking ─────────────────────────────────────────────────────
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# ── ChromaDB ─────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "data", "chroma_db")
CHROMA_COLLECTION_NAME = "rag_knowledge_base"

# ── Scraper ──────────────────────────────────────────────────────
MAX_SCRAPE_DEPTH = 2
SCRAPE_DELAY_SECONDS = 1.0
MAX_PAGES_PER_SITE = 50

# ── Retrieval ────────────────────────────────────────────────────
TOP_K_RESULTS = 5
