from __future__ import annotations


def _within(value: float, half: float, low: float, high: float) -> float:
    """Keep something between two ends, or in the middle if it is too big."""
    if high - low < 2 * half:
        return (low + high) / 2
    return min(max(value, low + half), high - half)
