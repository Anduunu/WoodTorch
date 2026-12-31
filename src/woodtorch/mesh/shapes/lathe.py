from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from woodtorch.mesh.colour import Colour
from woodtorch.mesh.mesh import Mesh
from woodtorch.mesh.vector import vector


def lathe(profile: Sequence[tuple[float, float]], colour: Colour, sides: int = 24) -> Mesh:
    """A round solid about z, from (radius, height) pairs listed upwards."""
    angles = [2 * math.pi * i / sides for i in range(sides)]
    rings = [[vector(r * math.cos(a), r * math.sin(a), z) for a in angles] for r, z in profile]
    triangles, faces = [], []
    for level, (low, high) in enumerate(zip(rings, rings[1:])):
        for i in range(sides):
            j = (i + 1) % sides
            triangles += [torch.stack((low[i], low[j], high[j])), torch.stack((low[i], high[j], high[i]))]
            faces += [level, level]
    for ring, face, flip in ((rings[0], len(profile), True), (rings[-1], len(profile) + 1, False)):
        for i in range(1, sides - 1):
            triangle = torch.stack((ring[0], ring[i], ring[i + 1]))
            triangles.append(triangle.flip(0) if flip else triangle)
            faces.append(face)
    count = len(triangles)
    return Mesh(
        torch.stack(triangles),
        torch.tensor(faces),
        torch.zeros(count, dtype=torch.long),
        vector(*colour).expand(count, 3),
    )
