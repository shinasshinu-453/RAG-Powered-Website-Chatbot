"""
Shared utility functions.
"""
import logging
import hashlib
import validators


def setup_logger(name: str) -> logging.Logger:
    """Create a configured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def is_valid_url(url: str) -> bool:
    """Validate a URL string."""
    return bool(validators.url(url))


def content_hash(text: str) -> str:
    """Generate a short SHA-256 hash for deduplication."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
