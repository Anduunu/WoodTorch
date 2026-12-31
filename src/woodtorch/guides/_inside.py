from __future__ import annotations

from torch import Tensor

from woodtorch.clamping import all_inside


def _inside(shape: Tensor, point: Tensor) -> bool:
    return bool(all_inside(shape, point))
