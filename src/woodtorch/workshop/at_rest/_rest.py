from __future__ import annotations

import torch

from woodtorch.mesh import Mesh


# What things look like at rest.


def _rest(mesh: Mesh, against_wall: bool) -> Mesh:
    low, high = mesh.bounds
    y = high[1] if against_wall else (low[1] + high[1]) / 2
    return mesh.moved(-torch.stack(((low[0] + high[0]) / 2, y, low[2])))
