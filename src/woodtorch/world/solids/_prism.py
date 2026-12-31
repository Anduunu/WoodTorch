from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor

from woodtorch.world.solids._points import _points
from woodtorch.world.solids.solid import Solid


def _prism(ring: Sequence[Sequence[Tensor]], opposite: Sequence[Sequence[Tensor]]) -> Solid:
    """Join two matching ends. Both are anticlockwise, seen from the second one's side."""
    n = len(ring)
    sides = tuple((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n))
    faces = (tuple(reversed(range(n))), tuple(range(n, 2 * n)), *sides)
    edges = (*((i, (i + 1) % n) for i in range(n)), (0, n))
    return Solid(_points([*ring, *opposite]), faces, edges)
