from __future__ import annotations

from torch import Tensor


def side_name(direction: Tensor) -> str:
    """The side of the finished piece that a direction mostly points to."""
    axis = int(direction.abs().argmax())
    low, high = (("left", "right"), ("front", "back"), ("bottom", "top"))[axis]
    return high if direction[axis] > 0 else low
