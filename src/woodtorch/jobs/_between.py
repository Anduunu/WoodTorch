from __future__ import annotations

from woodtorch.jobs.point import Point


def _between(a: Point, b: Point, part: float = 0.5) -> Point:
    return tuple(p + (q - p) * part for p, q in zip(a, b))
