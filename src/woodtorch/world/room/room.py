from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.world.room.space import Space
from woodtorch.world.solids._box import _box
from woodtorch.world.solids.solid import Solid

_SLAB = 1000.0  # How far the floor and ceiling carry on, so that nothing slips past them.


class Room:
    """The corner of a room. ``wall`` is how thick its walls are."""

    def __init__(
        self, width: Number, depth: Number, height: Number, wall: Number = 300.0,
        spaces: Sequence[Space] = (),
    ) -> None:
        self.width, self.depth, self.height, self.wall = as_tensors(width, depth, height, wall)
        self.spaces = tuple(spaces)
        for name in ("width", "depth", "height", "wall"):
            value = getattr(self, name)
            message = "The walls must be thicker than zero" if name == "wall" else f"The room's {name} must be more than zero"
            require((value > 0) & value.isfinite(), message)
        for space in self.spaces:
            long = self.width if space.wall == "back" else self.depth
            require((space.width > 0) & (space.height > 0) & (space.depth > 0),
                    "A space in a wall needs a width, height and depth of more than zero")
            require(space.depth <= self.wall,
                    "The space is deeper than the wall is thick. Make it shallower, or the wall thicker")
            require((space.from_corner >= 0) & (space.from_corner + space.width <= long),
                    f"The space doesn't fit along the {space.wall} wall. Move it or make it narrower")
            require((space.up >= 0) & (space.up + space.height <= self.height),
                    f"The space doesn't fit up the {space.wall} wall. Move it or make it shorter")

    def cells(self, wall: str) -> tuple[Tensor, Tensor, Tensor]:
        """Split a wall into a grid at the sides of its spaces.

        Returns where the grid lines are along the wall and up it, and how deep the wall
        has been cut into in each square, with shape ``(..., along, up)``. Along runs from
        the left of the back wall, or from the front of the right wall.
        """
        long, corner = (self.width + self.wall, self.width) if wall == "back" else (self.depth, self.depth)
        spaces = [space for space in self.spaces if space.wall == wall]
        zero = torch.zeros_like(long)
        sides = [(corner - s.from_corner - s.width, corner - s.from_corner) for s in spaces]
        ends = [(s.up, s.up + s.height) for s in spaces]

        def lines(pairs, last):
            values = torch.broadcast_tensors(zero, last, *(v for pair in pairs for v in pair))
            return torch.stack(values, -1).sort(-1).values

        along, up = torch.broadcast_tensors(lines(sides, long), lines(ends, self.height))
        middle_along = ((along[..., 1:] + along[..., :-1]) / 2).unsqueeze(-1)
        middle_up = ((up[..., 1:] + up[..., :-1]) / 2).unsqueeze(-2)
        cut = torch.zeros_like(middle_along * middle_up)
        for space, (left, right), (bottom, top) in zip(spaces, sides, ends):
            left, right, bottom, top, deep = (
                v[..., None, None] for v in (left, right, bottom, top, space.depth)
            )
            inside = (middle_along > left) & (middle_along < right) & (middle_up > bottom) & (middle_up < top)
            cut = torch.maximum(cut, torch.where(inside, deep, torch.zeros_like(deep)))
        return along, up, cut

    def _wall(self, wall: str) -> Solid:
        along, up, cut = self.cells(wall)
        near = self.depth if wall == "back" else self.width
        front, back = (near[..., None, None] + v for v in (cut, self.wall[..., None, None]))
        low, high = along[..., :-1, None], along[..., 1:, None]
        bottom, top = up[..., None, :-1], up[..., None, 1:]
        if wall == "back":
            solid = _box((low, front, bottom), (high, back, top))
        else:
            solid = _box((front, low, bottom), (back, high, top))
        return Solid(solid.corners.flatten(-4, -3), solid.faces, solid.edges, pieces=True)

    @property
    def solids(self) -> dict[str, Solid]:
        """Everything wood can't pass through."""

        def slab(low: Tensor, high: Tensor) -> Solid:
            start = torch.full_like(low, -10 * _SLAB)
            return _box((start, start, low), (self.width + 10 * _SLAB, self.depth + 10 * _SLAB, high))

        return {
            "floor": slab(torch.full_like(self.height, -_SLAB), torch.zeros_like(self.height)),
            "ceiling": slab(self.height, self.height + _SLAB),
            "back wall": self._wall("back"),
            "right wall": self._wall("right"),
        }
