from __future__ import annotations

from collections.abc import Sequence

from woodtorch.mesh.colour import Colour
from woodtorch.mesh.mesh import Mesh
from woodtorch.mesh.shapes.hexahedron import hexahedron
from woodtorch.mesh.vector import vector


def block(low: Sequence[float], high: Sequence[float], colour: Colour) -> Mesh:
    (x0, y0, z0), (x1, y1, z1) = low, high
    flat = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return hexahedron(vector(*(v for z in (z0, z1) for x, y in flat for v in (x, y, z))).view(8, 3), colour)
