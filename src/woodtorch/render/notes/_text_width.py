from __future__ import annotations


def _text_width(text: str, size: float = 21) -> float:
    """How wide some lettering is. Every letter is the same width."""
    return len(text) * size * 0.4
