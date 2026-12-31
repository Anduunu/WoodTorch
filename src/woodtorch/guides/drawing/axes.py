from __future__ import annotations

import torch
from torch import Tensor


def axes(x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    """A rotation that turns the x, y and z axes to these directions."""
    return torch.stack((x, y, z), dim=1)
