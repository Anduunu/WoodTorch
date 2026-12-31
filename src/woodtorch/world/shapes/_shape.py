from __future__ import annotations

import torch

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.placement import rotation
from woodtorch.world.solids._points import _points
from woodtorch.world.solids.solid import Solid


class _Shape:
    """Something in the room. Never modified.

    ``position`` is its left, front and bottom before it is turned. ``turn`` is in degrees
    about its own middle, anticlockwise seen from above.
    """

    def _place(self, width: Number, depth: Number, height: Number, position, turn: Number) -> None:
        if len(position) != 3:
            raise ValueError("Position must have three coordinates")
        values = as_tensors(width, depth, height, *position, turn)
        self.width, self.depth, self.height = values[:3]
        self.position, self.turn = values[3:6], values[6]
        for name in ("width", "depth", "height"):
            value = getattr(self, name)
            require((value > 0) & value.isfinite(), f"A shape's {name} must be more than zero")
        for value in values[3:]:
            require(value.isfinite(), "A shape's position must be finite")

    def _upright(self) -> Solid:
        """The shape before it is turned or moved."""
        raise NotImplementedError

    @property
    def solid(self) -> Solid:
        shape = self._upright()
        middle = _points([(self.width / 2, self.depth / 2, torch.zeros_like(self.width))])
        turned = (shape.corners - middle) @ rotation("z", self.turn).to(shape.corners).mT
        return Solid(turned + middle + _points([self.position]), shape.faces, shape.edges)
