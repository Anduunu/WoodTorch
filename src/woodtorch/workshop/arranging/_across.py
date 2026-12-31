from __future__ import annotations

import math
from collections.abc import Sequence


# Where they go.


def _across(size: Sequence[float], turn: float) -> tuple[float, float]:
    """How far something reaches along x and y, once it is turned."""
    angle = math.radians(turn)
    c, s = abs(math.cos(angle)), abs(math.sin(angle))
    return size[0] * c + size[1] * s, size[0] * s + size[1] * c
