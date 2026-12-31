from __future__ import annotations

import math

import torch
from torch import Tensor

from woodtorch.guides.drawing.axes import axes
from woodtorch.mesh import vector


def lean(direction: Tensor, degrees: float) -> Tensor:
    """A rotation that tips the z axis towards a level direction."""
    d = direction / direction.norm()
    angle = math.radians(degrees)
    up = vector(0, 0, 1)
    z = math.cos(angle) * up + math.sin(angle) * d
    y = torch.linalg.cross(up, d)
    return axes(torch.linalg.cross(y, z), y, z)
