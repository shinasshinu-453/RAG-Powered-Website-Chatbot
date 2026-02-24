# 📚 RAG Chatbot

A **Retrieval-Augmented Generation (RAG)** chatbot that lets you chat with your own documents — websites and PDFs — powered by [Groq](https://console.groq.com) (free LLM API) and [ChromaDB](https://www.trychroma.com/) for vector storage.

---

## ✨ Features

- 🌐 **Web Scraping** — Ingest URLs (crawls up to 2 levels deep)
- 📄 **PDF Upload** — Parse and index PDF documents
- 🔍 **Semantic Search** — Finds the most relevant chunks using `sentence-transformers`
- 🤖 **LLM Answers** — Powered by Groq's `llama-3.1-8b-instant` (free tier)
- 📌 **Source Citations** — Every answer cites which document/page it came from
- 🗑️ **Knowledge Base Management** — Clear or inspect your indexed sources via the UI

---

## 🏗️ Architecture

```
User Question
      │
      ▼
┌─────────────┐     ┌──────────────────┐     ┌───────────────┐
│  FastAPI UI │────▶│  Retriever       │────▶│  ChromaDB     │
│  (main.py)  │     │  (semantic search)│     │  (vector DB)  │
└─────────────┘     └──────────────────┘     └───────────────┘
      │                                               ▲
      │              ┌──────────────────┐             │
      │              │  Ingestion       │─────────────┘
      │              │  Scraper / PDF   │
      │              └──────────────────┘
      ▼
┌─────────────┐
│  Generator  │  ◀── Groq LLM (llama-3.1-8b-instant)
│  (answer +  │
│   citations)│
└─────────────┘
```

### Module Breakdown

| Module | Description |
|---|---|
| `ingestion/scraper.py` | Crawls websites using `requests` + `BeautifulSoup` |
| `ingestion/pdf_loader.py` | Extracts text from PDFs using `PyPDF2` |
| `processing/chunker.py` | Splits documents into overlapping chunks via LangChain |
| `storage/vector_store.py` | Manages ChromaDB collections and embeddings |
| `retrieval/retriever.py` | Semantic similarity search using `sentence-transformers` |
| `generation/generator.py` | Calls Groq API and formats answers with source citations |
| `utils/helpers.py` | Logger setup and URL validation |
| `config.py` | Centralised configuration (models, chunk sizes, paths) |
| `main.py` | FastAPI entry point with REST API routes |
| `static/` | HTML/CSS/JS frontend UI |

---

## 🚀 Setup & Usage

### Prerequisites

- Python 3.10+
- A free [Groq API key](https://console.groq.com) — takes ~1 minute to create

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/rag-chatbot.git
cd rag-chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
# Copy the example file
cp .env.example .env
```

Open `.env` and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

> **Note:** The HuggingFace key (`HF_API_KEY`) is optional and only needed if you swap in a HF-hosted LLM. Embeddings run locally with no API key required.

### 5. Run the server

```bash
uvicorn main:app --reload
```

Open your browser at **http://localhost:8000**.

---

## 🖥️ Using the Chatbot

1. **Add a source** — Paste a URL and click *Scrape*, or upload a PDF.
2. **Ask a question** — Type in the chat box and hit *Send*.
3. **View sources** — Each answer shows which documents were used.
4. **Clear KB** — Use the *Clear Knowledge Base* button to start fresh.

---

## ⚙️ Configuration

All settings live in [`config.py`](config.py):

| Setting | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | Local embedding model (no API key needed) |
| `GROQ_MODEL_NAME` | `llama-3.1-8b-instant` | LLM model via Groq API |
| `MAX_OUTPUT_TOKENS` | `1024` | Max tokens in LLM response |
| `CHUNK_SIZE` | `500` | Characters per text chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `TOP_K_RESULTS` | `5` | Number of chunks retrieved per query |
| `MAX_SCRAPE_DEPTH` | `2` | Link depth when crawling a website |
| `MAX_PAGES_PER_SITE` | `50` | Max pages scraped per domain |

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `fastapi` | Web framework & REST API |
| `uvicorn` | ASGI server |
| `sentence-transformers` | Local text embeddings |
| `chromadb` | Vector database |
| `groq` | LLM inference (free tier) |
| `langchain-text-splitters` | Document chunking |
| `PyPDF2` | PDF text extraction |
| `beautifulsoup4` | HTML parsing |
| `requests` | HTTP client |
| `python-dotenv` | Environment variable loading |
| `validators` | URL validation |
| `pytest` | Test framework |

---

## 💡 Solution Approach

This project implements the classic **RAG pipeline**:

1. **Ingestion** — Raw content (web pages or PDFs) is fetched and cleaned.
2. **Chunking** — Text is split into overlapping fixed-size chunks so semantic meaning is preserved across boundaries.
3. **Embedding** — Each chunk is converted into a dense vector using `all-MiniLM-L6-v2` (runs entirely locally, no API calls).
4. **Storage** — Vectors and their metadata are persisted in ChromaDB on disk.
5. **Retrieval** — At query time, the question is embedded and the top-K most similar chunks are retrieved via cosine similarity.
6. **Generation** — The retrieved chunks are injected into the LLM prompt as context, and Groq's Llama 3.1 returns a grounded, cited answer.

The key design decision is keeping **embeddings local** (no cost, offline-capable) while using **Groq for generation** (fast, free up to 14,400 requests/day), making the whole system free to run.

---

## 📁 Project Structure

```
rag-chatbot/
├── ingestion/
│   ├── scraper.py          # Website crawler
│   └── pdf_loader.py       # PDF parser
├── processing/
│   └── chunker.py          # Text chunker
├── storage/
│   └── vector_store.py     # ChromaDB management
├── retrieval/
│   └── retriever.py        # Semantic search
├── generation/
│   └── generator.py        # Groq LLM answer generation
├── utils/
│   └── helpers.py          # Logger, validators
├── static/
│   ├── index.html          # Web UI
│   ├── css/style.css
│   └── js/app.js
├── tests/                  # Pytest test suite
├── config.py               # Centralised config
├── main.py                 # FastAPI app entry point
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
└── .gitignore
```

---

## 📄 License

MIT License — free to use, modify, and distribute.
