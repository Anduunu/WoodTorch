from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch import Tensor

from woodtorch.render.painting._noise import _noise


@lru_cache(maxsize=16)
def _hatching(height: int, width: int, spacing: float, angle: float) -> Tensor:
    """Slightly uneven diagonal strokes: 1 on a stroke and 0 between them."""
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    across = x * math.cos(angle) + y * math.sin(angle) + _noise(height, width, spacing * 12, 1)
    strokes = (torch.sin(across * 2 * math.pi / spacing) * 1.6 + 0.2).clamp(0, 1)
    return strokes * (0.85 + 0.25 * _noise(height, width, 3, 2)).clamp(0, 1)
