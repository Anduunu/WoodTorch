from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Thing:
    """Something kept in a workshop.

    ``kept`` is "floor", "top" (of a worktop), "wall", or "lean" for wood standing against a
    wall. ``size`` is its width, depth and height. ``top`` is the length and width of its
    worktop, if small things can stand on it.
    """

    kept: str
    size: tuple[float, float, float]
    top: tuple[float, float] | None = None
