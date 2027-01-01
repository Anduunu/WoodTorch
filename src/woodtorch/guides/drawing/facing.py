from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.mesh import vector

_OUTWARDS = {
    "start": (-1, 0, 0), "end": (1, 0, 0), "reference_edge": (0, -1, 0), "far_edge": (0, 1, 0), "bottom": (0, 0, -1), "top": (0, 0, 1),
}


def facing(first: str, towards: Tensor, second: str, second_towards: Tensor) -> Tensor:
    """The rotation that turns a board so that two of its faces, side by side, point these ways."""
    a, b = (vector(*_OUTWARDS[name]) for name in (first, second))
    own = torch.stack((a, b, torch.linalg.cross(a, b)), -1)
    turned = torch.stack((towards, second_towards, torch.linalg.cross(towards, second_towards)), -1)
    return turned @ own.mT
