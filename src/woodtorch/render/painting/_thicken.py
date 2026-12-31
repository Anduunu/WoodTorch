from __future__ import annotations

from torch import Tensor


def _thicken(mask: Tensor, size: int) -> Tensor:
    """Grow the marked pixels into a square of this size."""
    for axis in (0, 1):
        grown, length = mask.clone(), mask.shape[axis]
        for step in range(1, size // 2 + 1):
            grown.narrow(axis, step, length - step).logical_or_(mask.narrow(axis, 0, length - step))
            grown.narrow(axis, 0, length - step).logical_or_(mask.narrow(axis, step, length - step))
        mask = grown
    return mask
