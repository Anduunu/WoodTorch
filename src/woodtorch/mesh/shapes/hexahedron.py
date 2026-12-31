from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.mesh.colour import Colour
from woodtorch.mesh.mesh import Mesh
from woodtorch.mesh.vector import vector


def hexahedron(corners: Tensor, colour: Colour, end_colour: Colour | None = None) -> Mesh:
    """A six-sided solid. ``corners`` are ordered as in ``PlacedBoard.corners``."""
    quads = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5))
    index = torch.tensor([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    faces = torch.arange(6).repeat_interleave(2)
    colours = vector(*colour).repeat(12, 1)
    if end_colour is not None:
        colours[8:] = vector(*end_colour)
    corners = corners.detach().double()
    return Mesh(corners[index], faces, torch.zeros(12, dtype=torch.long), colours)
