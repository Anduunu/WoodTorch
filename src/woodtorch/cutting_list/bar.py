from __future__ import annotations

from typing import NamedTuple


class Bar(NamedTuple):
    """One length of wood, and what a section cuts from it.

    ``number`` counts the lengths of that kind of wood from 1. ``used`` is how much of it was already gone,
    so 0 means that it is new. ``pieces`` are names and lengths, longest first, and ``left`` is what remains.
    """

    number: int
    used: float
    pieces: tuple[tuple[str, float], ...]
    left: float

    @property
    def is_new(self) -> bool:
        return self.used == 0
