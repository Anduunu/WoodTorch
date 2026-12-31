from __future__ import annotations

from collections.abc import Sequence


def _marks(which: Sequence[int]) -> str:
    """Such as "marks 1, 2 and 4", for the first, second and fourth."""
    *most, last = (str(i + 1) for i in which)
    return f"marks {', '.join(most)} and {last}" if most else f"mark {last}"
