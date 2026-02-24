"""
FastAPI application — entry point for the RAG chatbot.
Serves the web UI and exposes REST API endpoints.
"""
import sys
import os
import io

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ingestion.scraper import scrape_website
from ingestion.pdf_loader import load_pdf
from processing.chunker import chunk_documents
from storage.vector_store import (
    get_or_create_collection,
    add_chunks,
    clear_collection,
    get_collection_sources,
)
from retrieval.retriever import retrieve
from generation.generator import generate_answer
from utils.helpers import setup_logger, is_valid_url

logger = setup_logger("main")

app = FastAPI(title="RAG Chatbot", version="1.0.0")

# ── Serve static files ───────────────────────────────────────────
static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")


# ── Request / Response Models ────────────────────────────────────
class ScrapeRequest(BaseModel):
    url: str


class ChatRequest(BaseModel):
    query: str


class ScrapeResponse(BaseModel):
    message: str
    pages_scraped: int
    chunks_stored: int


class ChatResponse(BaseModel):
    answer: str
    sources: list


# ── Routes ───────────────────────────────────────────────────────
@app.get("/")
async def serve_ui():
    """Serve the main HTML page."""
    return FileResponse(os.path.join(static_dir, "index.html"))


@app.post("/api/scrape", response_model=ScrapeResponse)
async def scrape_url(request: ScrapeRequest):
    """Scrape a website URL and ingest it into the knowledge base."""
    url = request.url.strip()

    if not is_valid_url(url):
        raise HTTPException(status_code=400, detail="Invalid URL provided.")

    logger.info(f"Scraping URL: {url}")

    # 1. Scrape
    documents = scrape_website(url)
    if not documents:
        raise HTTPException(status_code=400, detail="No content could be extracted from the URL.")

    # 2. Chunk
    chunks = chunk_documents(documents)

    # 3. Store
    collection = get_or_create_collection()
    added = add_chunks(collection, chunks)

    return ScrapeResponse(
        message=f"Successfully scraped {len(documents)} pages.",
        pages_scraped=len(documents),
        chunks_stored=added,
    )


@app.post("/api/upload", response_model=ScrapeResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF and ingest it into the knowledge base."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    logger.info(f"Uploading PDF: {file.filename}")

    contents = await file.read()
    file_stream = io.BytesIO(contents)

    # 1. Parse PDF
    documents = load_pdf(file_stream, filename=file.filename)
    if not documents:
        raise HTTPException(status_code=400, detail="No text could be extracted from the PDF.")

    # 2. Chunk
    chunks = chunk_documents(documents)

    # 3. Store
    collection = get_or_create_collection()
    added = add_chunks(collection, chunks)

    return ScrapeResponse(
        message=f"Successfully loaded {len(documents)} pages from {file.filename}.",
        pages_scraped=len(documents),
        chunks_stored=added,
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Answer a question using the knowledge base."""
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    logger.info(f"Chat query: {query}")

    # 1. Retrieve
    collection = get_or_create_collection()
    results = retrieve(query, collection)

    # 2. Generate
    response = generate_answer(query, results)

    return ChatResponse(answer=response["answer"], sources=response["sources"])


@app.delete("/api/clear")
async def clear_kb():
    """Clear the entire knowledge base."""
    logger.info("Clearing knowledge base...")
    clear_collection()
    return {"message": "Knowledge base cleared."}


@app.get("/api/sources")
async def list_sources():
    """List all ingested sources."""
    sources = get_collection_sources()
    return {"sources": sources}
