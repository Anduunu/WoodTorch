from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.mesh.mesh import Mesh


def flat_faces(corners: Tensor, colours: Tensor) -> Mesh:
    """One solid made of four-sided faces, with a colour for each. ``corners`` has shape ``(faces, 4, 3)``."""
    corners = corners.detach().double()
    triangles = corners[:, [[0, 1, 2], [0, 2, 3]]].flatten(0, 1)
    which = torch.arange(len(corners)).repeat_interleave(2)
    return Mesh(triangles, which, torch.zeros_like(which), colours[which])
