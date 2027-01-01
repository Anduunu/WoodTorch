from __future__ import annotations

import math

from woodtorch.jobs.point import Point


def _direction(a: Point, b: Point) -> Point:
    """The direction from one point to another, with a length of 1."""
    gone = [q - p for p, q in zip(a, b)]
    size = math.hypot(*gone) or 1.0
    return tuple(one / size for one in gone)
