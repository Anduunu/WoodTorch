"""Where a clamp can hold a glued joint.

Wet glue is slippery, so every glued joint must be clamped. ``Project.join`` refuses one that
can't be, and the guides use the same rules to show where each clamp goes. The shape of each
kind of clamp is in ``tools.py``.

Everything here is worked out for one design at a time, with the work turned so that the
top part is pressed straight down onto the one under it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from woodtorch.tools import CLAMPS, Clamp

MOST_AT_ONCE = 2  # Two clamps hold any row of joints, one at each end.
_DRILL_ROOM = 34.0  # The middle of a clamp's arm must be this far from a screw, or the drill hits it.
_STEP = 6.0  # How closely to look for a place.
_WAYS = ((0.0, 1.0), (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0))  # Which way a clamp may point, front first.


@dataclass(frozen=True, eq=False)
class ClampSpot:
    """Where a clamp holds a joint. ``point`` is on the underside, for the lower jaw."""

    point: Tensor
    inwards: Tensor
    gap: float
    on_bench: bool
    clamp: Clamp

    def clear_of(self, screw: Tensor) -> bool:
        """Whether there is room to drill here with the clamp on."""
        return bool(_distance(self.point[None, :2], self.inwards[:2], screw[:2], self.clamp) >= _DRILL_ROOM)


@dataclass(frozen=True, eq=False)
class Solid:
    """Something in the way: its outline from above, and its lowest and highest points."""

    outline: Tensor
    low: float
    high: float

    @classmethod
    def around(cls, corners: Tensor) -> Solid:
        return cls(outline(corners), corners[:, 2].min().item(), corners[:, 2].max().item())


def _distance(points: Tensor, way: Tensor, screw: Tensor, clamp: Clamp) -> Tensor:
    """How far a screw is from a clamp's arm, which runs back from each of these points."""
    away = screw - points
    along = (away @ -way).clamp(0, clamp.back)
    return (away + along[:, None] * way).norm(dim=-1)


def clamps_needed(joints: int) -> int:
    """Two clamps hold any number of joints in a row, because the wood between them is stiff."""
    return min(MOST_AT_ONCE, joints)


def lying(up: Tensor) -> Tensor:
    """The rotation that makes ``up`` point upwards, with the top of the piece to the right."""
    if up[2] > 0.999:
        return torch.eye(3, dtype=up.dtype)
    x = up.new_tensor([0.0, 0.0, 1.0] if up[2].abs() < 0.999 else [1.0, 0.0, 0.0])
    x = x - (x @ up) * up
    x = x / x.norm()
    return torch.stack((x, torch.linalg.cross(up, x), up))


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


# Shapes seen from above.


def outline(corners: Tensor) -> Tensor:
    """The convex outline of some points seen from above, anticlockwise."""
    points = sorted({(round(p[0], 4), round(p[1], 4)) for p in corners.tolist()})

    def half(sequence):
        chain = []
        for p in sequence:
            while len(chain) > 1 and _cross(chain[-2], chain[-1], p) <= 0:
                chain.pop()
            chain.append(p)
        return chain[:-1]

    return torch.tensor(half(points) + half(reversed(points)), dtype=torch.float64)


def _cross(o, a, b) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def all_inside(shape: Tensor, points: Tensor) -> Tensor:
    """Which of many points are inside an outline, by more than a hair."""
    edges = shape.roll(-1, 0) - shape
    away = points[..., None, :2] - shape
    crossed = edges[:, 0] * away[..., 1] - edges[:, 1] * away[..., 0]
    return (crossed > 0.1 * edges.norm(dim=-1)).all(-1)


def shared_area(a: Tensor, b: Tensor) -> Tensor:
    """Clip one level outline by another."""
    height = a[0, 2].item()
    shape = [tuple(p) for p in outline(a).tolist()]
    edges = outline(b).tolist()
    for start, end in zip(edges, edges[1:] + edges[:1]):
        clipped = []
        for p, q in zip(shape, shape[1:] + shape[:1]):
            dp, dq = _cross(start, end, p), _cross(start, end, q)
            if dp >= 0:
                clipped.append(p)
            if dp * dq < 0:
                t = dp / (dp - dq)
                clipped.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        shape = clipped
    return torch.tensor([(x, y, height) for x, y in shape], dtype=torch.float64).reshape(-1, 3)
