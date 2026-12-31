from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, eq=False)
class Solid:
    """A solid shape with flat faces and no hollows.

    ``corners`` has shape ``(..., n, 3)``. ``faces`` lists the corners of each face,
    anticlockwise seen from outside. ``edges`` needs only one edge for each direction.
    If it is made of several ``pieces``, ``corners`` is ``(..., pieces, n, 3)``.
    """

    corners: Tensor
    faces: tuple[tuple[int, ...], ...]
    edges: tuple[tuple[int, int], ...]
    pieces: bool = False

    @property
    def normals(self) -> Tensor:
        a, b, c = (self.corners[..., [f[i] for f in self.faces], :] for i in range(3))
        return torch.nn.functional.normalize(torch.linalg.cross(b - a, c - b), dim=-1)

    @property
    def directions(self) -> Tensor:
        starts, ends = (self.corners[..., [e[i] for e in self.edges], :] for i in (0, 1))
        return torch.nn.functional.normalize(ends - starts, dim=-1)
