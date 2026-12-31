from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from woodtorch.clamping._distance import _distance
from woodtorch.clamping.all_inside import all_inside
from woodtorch.clamping.clamp_spot import _DRILL_ROOM, ClampSpot
from woodtorch.clamping.outline import outline
from woodtorch.clamping.solid import Solid
from woodtorch.tools import CLAMPS, Clamp

_STEP = 6.0  # How closely to look for a place.
_WAYS = ((0.0, 1.0), (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0))  # Which way a clamp may point, front first.


def find_spot(
    area: Tensor, top: float, bottom: float, wood: Sequence[Solid], benches: Sequence[Solid] = (),
    screws: Sequence[Tensor] = (), *, clamp: Clamp = CLAMPS[0], any_will_do: bool = False,
) -> ClampSpot | None:
    """The best place that ``clamp`` can reach without hitting anything, or ``None``.

    ``area`` is where the parts meet. ``top`` and ``bottom`` are the outsides of the two parts.
    A place clear of every one of the joint's ``screws`` is best, then one clear of any of them.
    """
    if len(area) < 3:
        return None
    area = area[:, :2]
    low, high = area.amin(0), area.amax(0)
    inset = torch.minimum(torch.full_like(low, clamp.pad + 1), (high - low) * 0.3)
    axes = [
        torch.linspace(start, end, max(3, min(25, int((end - start) / _STEP) + 2)), dtype=area.dtype)
        for start, end in zip((low + inset).tolist(), (high - inset).tolist())
    ]
    grid = torch.cartesian_prod(*axes)
    grid = grid[all_inside(outline(area), grid)]
    if not len(grid):
        return None
    central = -(grid - (low + high) / 2).norm(dim=-1)

    pad, bar = clamp.pad, -clamp.reach
    steps = round((clamp.back + pad) / 10) + 1
    along = torch.cat([torch.linspace(-clamp.back, pad, steps, dtype=area.dtype), area.new_tensor([bar, -clamp.bar_back])])
    across = area.new_tensor([-pad, 0.0, pad])
    reach = along[:, None].expand(-1, 3).flatten()
    solids = [(solid, solid.outline.amin(0), solid.outline.amax(0)) for solid in (*wood, *benches)]
    best: tuple[float, ClampSpot] | None = None
    # Go around the wood alone, or around the wood and the bench that it rests on.
    for bench in (None, *(benches if bottom < 1 else ())):
        under = bottom if bench is None else bench.low
        if top - under > clamp.opens:
            continue
        parts = (  # Each part of the clamp, with the heights that it fills.
            (reach >= -clamp.bar_back, under - clamp.lower_jaw, under),
            (reach >= -clamp.back, top, top + clamp.upper_jaw),
            ((reach <= bar) & (reach >= -clamp.bar_back), under - clamp.lower_jaw, under + clamp.bar_length),
            (reach >= -pad, top, top + clamp.handle),
        )
        for way in _WAYS:
            forwards, sideways = area.new_tensor(way), area.new_tensor((-way[1], way[0]))
            shape = (along[:, None, None] * forwards + across[None, :, None] * sideways).flatten(0, 1)
            points = grid[:, None] + shape
            clear = torch.ones(len(grid), dtype=torch.bool)
            if bench is not None:
                clear &= all_inside(bench.outline, grid)
            nearest, furthest = points.amin((0, 1)), points.amax((0, 1))
            for solid, solid_low, solid_high in solids:
                in_the_way = [which for which, start, end in parts if solid.low < end - 0.5 and solid.high > start + 0.5]
                if not in_the_way or (nearest > solid_high).any() or (furthest < solid_low).any():
                    continue
                for which in in_the_way:
                    clear &= ~all_inside(solid.outline, points[:, which]).any(-1)
            if not clear.any():
                continue
            scores = central
            if screws:
                free = torch.stack([_distance(grid, forwards, screw[:2], clamp) >= _DRILL_ROOM for screw in screws])
                scores = central + 1000.0 * free.all(0) + 1000.0 * free.any(0)
            index = int(torch.where(clear, scores, -torch.inf).argmax())
            if best is None or scores[index] > best[0] + 0.01:
                point = torch.stack((*grid[index], area.new_tensor(under)))
                inwards = area.new_tensor((*way, 0.0))
                best = scores[index].item(), ClampSpot(point, inwards, top - under, bench is not None, clamp)
                if any_will_do:
                    return best[1]
    return None if best is None else best[1]
