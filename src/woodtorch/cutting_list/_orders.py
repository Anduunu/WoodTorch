from __future__ import annotations

from itertools import permutations

_EVERY_ORDER = 5  # More kinds than this have too many orders to try them all.


def _orders(kinds: int) -> list[tuple[int, ...]]:
    """The orders in which to try fitting the kinds of piece. Trying several finds a way with fewer lengths."""
    usual = tuple(range(kinds))
    if kinds <= _EVERY_ORDER:
        return list(permutations(usual))
    # Otherwise try each kind first, then each pair.
    first = [*((i,) for i in usual), *((i, j) for i in usual for j in usual if i != j)]
    return [usual, *((*front, *(i for i in usual if i not in front)) for front in first)]
