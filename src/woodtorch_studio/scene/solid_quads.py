from __future__ import annotations

from woodtorch.world import Solid
from woodtorch_studio.scene.quad import Quad


def solid_quads(solid: Solid) -> list[Quad]:
    corners = solid.corners.tolist()
    return [([tuple(corners[i]) for i in face], "") for face in solid.faces]
