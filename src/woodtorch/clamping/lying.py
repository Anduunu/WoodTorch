from __future__ import annotations

import torch
from torch import Tensor


def lying(up: Tensor) -> Tensor:
    """The rotation that makes ``up`` point upwards, with the top of the piece to the right."""
    if up[2] > 0.999:
        return torch.eye(3, dtype=up.dtype)
    x = up.new_tensor([0.0, 0.0, 1.0] if up[2].abs() < 0.999 else [1.0, 0.0, 0.0])
    x = x - (x @ up) * up
    x = x / x.norm()
    return torch.stack((x, torch.linalg.cross(up, x), up))
