from __future__ import annotations

import re
import unicodedata


CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x1f\x7f-\x9f]")
WHITESPACE_PATTERN = re.compile(r"\s+")


def strip_control_characters(text: str) -> str:
    cleaned = []
    for char in text:
        category = unicodedata.category(char)
        if category.startswith("C") and char not in {"\t", "\n", "\r"}:
            continue
        cleaned.append(char)
    return CONTROL_CHAR_PATTERN.sub(" ", "".join(cleaned))


def normalize_whitespace(text: str) -> str:
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def preprocess_report(text: str | None) -> str:
    """Lowercase and normalize report text while preserving medical negation."""
    if text is None:
        return ""
    without_controls = strip_control_characters(text)
    normalized = normalize_whitespace(without_controls)
    return normalized.lower()
