from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor


@lru_cache(maxsize=64)
def _noise(height: int, width: int, size: float, seed: int = 0) -> Tensor:
    """Smooth random values, mostly from -1 to 1, with blobs about ``size`` pixels wide.

    The same picture always gets the same noise. Don't change the result in place.
    """
    random = torch.Generator().manual_seed(seed)
    coarse = torch.randn(1, 1, int(height / size) + 3, int(width / size) + 3, generator=random)
    smooth = torch.nn.functional.interpolate(
        coarse, size=(height, width), mode="bilinear", align_corners=False
    )[0, 0]
    return smooth / smooth.std() / 1.5
