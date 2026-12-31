from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

from woodtorch.render.painting._noise import _noise


@lru_cache(maxsize=16)
def _wobble(height: int, width: int, zoom: int, seed: int) -> Tensor:
    """For each pixel, the index of a neighbour up to about half a page unit away."""
    shifts = [
        (_noise(height, width, 38 * zoom, seed + i) * 0.5 * zoom).round().long() for i in (0, 1)
    ]
    y = (torch.arange(height)[:, None] + shifts[0]).clamp(0, height - 1)
    x = (torch.arange(width)[None] + shifts[1]).clamp(0, width - 1)
    return y * width + x
