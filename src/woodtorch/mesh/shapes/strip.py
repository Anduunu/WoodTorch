from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.mesh.colour import Colour
from woodtorch.mesh.mesh import Mesh
from woodtorch.mesh.shapes.hexahedron import hexahedron
from woodtorch.mesh.vector import vector


def strip(start: Tensor, end: Tensor, width: float, height: float, colour: Colour) -> Mesh:
    """A thin flat bar lying on a level surface, such as a pencil line."""
    along = end - start
    side = vector(-along[1].item(), along[0].item(), 0)
    side = side / side.norm() * width / 2
    up = vector(0, 0, height)
    flat = [start - side, end - side, end + side, start + side]
    return hexahedron(torch.stack(flat + [p + up for p in flat]), colour)
