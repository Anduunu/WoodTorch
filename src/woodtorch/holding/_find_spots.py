from __future__ import annotations

import torch

from woodtorch.clamping import ClampSpot, Solid, find_spot
from woodtorch.holding._lines import _Line
from woodtorch.holding.way import Way
from woodtorch.mesh import vector

_SAW_ROOM = 10.0  # Clamps must be this far from each side of the line, so that the saw doesn't hit them.
_STROKE = 200.0  # How far the saw goes past the ends of the line.


def _find_spots(line: _Line, held: tuple[float, float, float, float], bench: Solid, way: Way) -> tuple[ClampSpot, ...] | None:
    """A place for each of two clamps, one in each half of the wood on the bench, or ``None``.

    ``held`` is that wood's lowest and highest x, then its lowest and highest y.
    """
    left, right, front, back = held
    if right <= left or back <= front:
        return None
    corners = [(0, 0), (line.length, 0), (line.far_end, line.width), (line.far_start, line.width)]
    board = Solid.around(torch.stack([vector(x, y, z) for x, y in corners for z in (0, line.thickness)]))
    if line.along:
        start, end = vector(min(0, line.far_start), line.near, 0), vector(max(line.length, line.far_end), line.near, 0)
    else:
        start, end = vector(line.near, 0, 0), vector(line.far, line.width, 0)
    ahead = (end - start) / (end - start).norm()
    aside = vector(-ahead[1].item(), ahead[0].item(), 0) * _SAW_ROOM
    start, end = start - ahead * _STROKE, end + ahead * _STROKE
    # Nothing may be where the saw goes, at any height.
    path = Solid.around(torch.stack([p + s * aside + vector(0, 0, z) for p in (start, end) for s in (-1, 1) for z in (-400, 400)]))
    middle, spots = (left + right) / 2, []
    for clamp, (a, b) in zip(way.clamps, ((left, middle), (middle, right))):
        area = torch.stack([vector(a, front, 0), vector(b, front, 0), vector(b, back, 0), vector(a, back, 0)])
        spots.append(find_spot(area, line.thickness, 0.0, [board, path], [bench], clamp=clamp, any_will_do=True))
    if any(spot is None or not spot.on_bench for spot in spots):
        return None
    apart = (spots[0].point - spots[1].point).norm().item()
    return tuple(spots) if apart >= sum(clamp.pad for clamp in way.clamps) else None
