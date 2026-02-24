"""
Recursive website scraper using BeautifulSoup.
"""
import time
from collections import deque
from urllib.parse import urljoin, urlparse
from dataclasses import dataclass, field
from typing import List, Optional

import requests
from bs4 import BeautifulSoup

from config import MAX_SCRAPE_DEPTH, SCRAPE_DELAY_SECONDS, MAX_PAGES_PER_SITE
from utils.helpers import setup_logger, is_valid_url

logger = setup_logger(__name__)


@dataclass
class Document:
    """A scraped document with text content and metadata."""
    text: str
    metadata: dict = field(default_factory=dict)


def _extract_text(soup: BeautifulSoup) -> str:
    """Extract readable text from HTML."""
    # Remove script / style elements
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    # Grab meaningful text from content tags
    content_tags = soup.find_all(["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "article", "td", "th", "blockquote"])
    texts = [tag.get_text(strip=True) for tag in content_tags if tag.get_text(strip=True)]
    return "\n".join(texts)


def _get_page_title(soup: BeautifulSoup) -> str:
    """Extract page title."""
    title_tag = soup.find("title")
    return title_tag.get_text(strip=True) if title_tag else "Untitled"


def _extract_links(soup: BeautifulSoup, base_url: str, base_domain: str) -> List[str]:
    """Extract same-domain links from the page."""
    links = []
    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"]
        full_url = urljoin(base_url, href)

        # Only follow same-domain, HTTP links
        parsed = urlparse(full_url)
        if parsed.scheme not in ("http", "https"):
            continue
        if parsed.netloc != base_domain:
            continue

        # Skip non-page resources
        skip_extensions = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".pdf",
                           ".css", ".js", ".zip", ".mp4", ".mp3", ".ico")
        if any(parsed.path.lower().endswith(ext) for ext in skip_extensions):
            continue

        # Strip fragments
        clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        if parsed.query:
            clean_url += f"?{parsed.query}"
        links.append(clean_url)
    return links


def scrape_website(url: str, max_depth: Optional[int] = None) -> List[Document]:
    """
    Recursively scrape a website and return a list of Documents.

    Args:
        url: The starting URL to scrape.
        max_depth: Maximum recursion depth (default: config value).

    Returns:
        List of Document objects with text and metadata.
    """
    if max_depth is None:
        max_depth = MAX_SCRAPE_DEPTH

    if not is_valid_url(url):
        logger.error(f"Invalid URL: {url}")
        return []

    base_domain = urlparse(url).netloc
    visited = set()
    documents: List[Document] = []

    # BFS queue: (url, depth)
    queue = deque([(url, 0)])

    while queue and len(documents) < MAX_PAGES_PER_SITE:
        current_url, depth = queue.popleft()

        if current_url in visited:
            continue
        visited.add(current_url)

        try:
            logger.info(f"Scraping (depth={depth}): {current_url}")
            response = requests.get(
                current_url,
                timeout=15,
                headers={"User-Agent": "RAGChatbot/1.0 (Educational Project)"}
            )
            response.raise_for_status()

            # Only process HTML pages
            content_type = response.headers.get("Content-Type", "")
            if "text/html" not in content_type:
                continue

            soup = BeautifulSoup(response.text, "html.parser")
            text = _extract_text(soup)

            if text.strip():
                doc = Document(
                    text=text,
                    metadata={
                        "source_url": current_url,
                        "title": _get_page_title(soup),
                        "scrape_depth": depth,
                        "source_type": "website",
                    }
                )
                documents.append(doc)
                logger.info(f"  → Extracted {len(text)} chars from {current_url}")

            # Follow links if within depth limit
            if depth < max_depth:
                child_links = _extract_links(soup, current_url, base_domain)
                for link in child_links:
                    if link not in visited:
                        queue.append((link, depth + 1))

            # Rate-limit
            time.sleep(SCRAPE_DELAY_SECONDS)

        except requests.RequestException as e:
            logger.warning(f"  ✗ Failed to scrape {current_url}: {e}")
            continue

    logger.info(f"Scraping complete: {len(documents)} pages from {url}")
    return documents
