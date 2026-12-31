from __future__ import annotations

import math

import torch
from torch import Tensor

from woodtorch.mesh import Mesh


def _grain(mesh: Mesh, points: Tensor) -> Tensor:
    """How dark the wood grain is at some points on a board, from 0 to 1."""
    corner, start, end = mesh.triangles[0, 0], mesh.triangles[4, 1], mesh.triangles[4, 2]
    along = torch.nn.functional.normalize(start - corner, dim=0)
    up = torch.nn.functional.normalize(end - start, dim=0)
    axes = torch.stack((along, torch.linalg.cross(up, along), up), -1)
    size = (mesh.points - corner) @ axes
    x, y, z = ((points - corner) @ axes).unbind(-1)
    # Boards of different sizes come from different parts of the tree.
    seed = (size[:, 0].amax() * 0.013 + size[:, 1].amax() * 0.07).item()
    middle = size[:, 1].amax() * (0.5 + 0.3 * math.sin(seed))
    bend = 9 * torch.sin(x / 170 + seed) + 4 * torch.sin(x / 61 + 2 * seed)
    rings = torch.hypot(y - middle - bend, z + 28)
    lines = (0.5 + 0.5 * torch.sin(rings * 0.42 + 1.2 * torch.sin(x / 240 + seed))) ** 9
    # Lines fade in and out along the board, like light pencil strokes.
    fade = 0.6 + 0.4 * torch.sin(x / 95 + rings * 0.13 + seed)
    # Where a ring lies level with the surface it would be a wide smudge, so leave it out.
    steep = ((y - middle - bend).abs() / rings * 2.2).clamp(max=1) ** 2
    return lines * fade * torch.where((z - size[:, 2].amax()).abs() < 0.5, steep, 1.0)
