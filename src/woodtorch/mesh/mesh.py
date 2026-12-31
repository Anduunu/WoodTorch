from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True, eq=False)
class Mesh:
    """Triangles, with the face and body each belongs to, and its colour.

    Lines are drawn between bodies, and where two faces of a body meet at a crease.
    """

    triangles: Tensor  # (n, 3, 3)
    faces: Tensor  # (n,)
    bodies: Tensor  # (n,)
    colours: Tensor  # (n, 3)

    def moved(self, position: Tensor, rotation: Tensor | None = None) -> Mesh:
        turned = self.triangles if rotation is None else self.triangles @ rotation.mT
        return Mesh(turned + position, self.faces, self.bodies, self.colours)

    @property
    def points(self) -> Tensor:
        return self.triangles.reshape(-1, 3)

    @property
    def bounds(self) -> tuple[Tensor, Tensor]:
        return self.points.amin(0), self.points.amax(0)
