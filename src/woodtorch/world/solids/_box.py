from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor

from woodtorch.placement._faces import _FACES
from woodtorch.world.solids._box_edges import _BOX_EDGES
from woodtorch.world.solids._points import _points
from woodtorch.world.solids.solid import Solid


def _box(low: Sequence[Tensor], high: Sequence[Tensor]) -> Solid:
    (x0, y0, z0), (x1, y1, z1) = low, high
    flat = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return Solid(_points([(x, y, z) for z in (z0, z1) for x, y in flat]), tuple(_FACES.values()), _BOX_EDGES)
