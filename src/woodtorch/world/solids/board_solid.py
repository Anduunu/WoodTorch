from __future__ import annotations

from woodtorch.placement import PlacedBoard
from woodtorch.placement._faces import _FACES
from woodtorch.world.solids._box_edges import _BOX_EDGES
from woodtorch.world.solids.solid import Solid


def board_solid(part: PlacedBoard) -> Solid:
    return Solid(part.corners, tuple(_FACES.values()), _BOX_EDGES)
