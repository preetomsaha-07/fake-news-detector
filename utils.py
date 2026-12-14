"""
utils.py — small shared helpers (input sanitization, text summarization, formatting).
"""

import re
from datetime import datetime


def sanitize_input(text: str) -> str:
    """Strip control characters and HTML-ish markup while preserving readable text."""
    if not text:
        return ""
    # Remove control characters except newlines/tabs
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Strip any HTML tags a user might paste
    text = re.sub(r"<[^>]+>", "", text)
    return text.strip()


def generate_summary(text: str, max_length: int = 200) -> str:
    """Produce a short plain-text summary for dashboard display."""
    if not text:
        return ""
    if len(text) <= max_length:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text)
    summary = ""
    for sentence in sentences:
        if len(summary) + len(sentence) + 1 <= max_length:
            summary += (sentence.strip() + " ").strip() + " "
        else:
            break
    result = summary.strip() or text[:max_length]
    return result.rstrip(". ") + "..."


def format_timestamp(iso_str: str | None) -> str:
    """Format an ISO timestamp into a human-readable string."""
    if not iso_str:
        return "Just now"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%B %d, %Y at %I:%M %p")
    except (ValueError, AttributeError):
        return "Just now"
