"""
PDF document loader using PyPDF2.
"""
import os
from typing import List, Union, BinaryIO
from dataclasses import dataclass, field

from PyPDF2 import PdfReader

from utils.helpers import setup_logger

logger = setup_logger(__name__)


@dataclass
class Document:
    """A document with text content and metadata."""
    text: str
    metadata: dict = field(default_factory=dict)


def load_pdf(source: Union[str, BinaryIO], filename: str = None) -> List[Document]:
    """
    Load a PDF and return a list of Documents (one per page).

    Args:
        source: File path (str) or file-like object (e.g. FastAPI UploadFile).
        filename: Original filename (used when source is a file-like object).

    Returns:
        List of Document objects, one per page.
    """
    documents: List[Document] = []

    try:
        if isinstance(source, str):
            if not os.path.isfile(source):
                logger.error(f"PDF file not found: {source}")
                return []
            filename = filename or os.path.basename(source)
            reader = PdfReader(source)
        else:
            filename = filename or "uploaded.pdf"
            reader = PdfReader(source)

        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()

            if text:
                doc = Document(
                    text=text,
                    metadata={
                        "source_file": filename,
                        "page_number": page_num,
                        "total_pages": len(reader.pages),
                        "source_type": "pdf",
                    }
                )
                documents.append(doc)

        logger.info(f"Loaded {len(documents)} pages from PDF: {filename}")

    except Exception as e:
        logger.error(f"Failed to load PDF {filename}: {e}")

    return documents
