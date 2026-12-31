from __future__ import annotations

import torch

from woodtorch.mesh import Mesh, vector
from woodtorch_studio.scene.quad import Quad
from woodtorch_studio.scene.triangles import triangles

_PAPER = (0.95, 0.94, 0.92)


def _mesh(quads: list[Quad]) -> Mesh:
    shapes, owners = triangles(quads)
    faces = [i for i, (corners, _) in enumerate(quads) for _ in range(len(corners) - 2)]
    known = sorted(set(owners))
    count = len(shapes)
    return Mesh(
        torch.tensor(shapes, dtype=torch.float64), torch.tensor(faces),
        torch.tensor([known.index(o) for o in owners]), vector(*_PAPER).expand(count, 3),
    )
