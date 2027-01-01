from __future__ import annotations

import itertools

from woodtorch.jobs.point import Point


def near(point: Point, size: float = 90.0) -> tuple[Point, ...]:
    """Points to frame a picture closely round this one, for its ``focus``. It shows ``size`` millimetres each way."""
    return tuple(tuple(one + way * size for one, way in zip(point, ways)) for ways in itertools.product((-1, 1), repeat=3))
