from __future__ import annotations

import torch

from woodtorch._tensors import Number
from woodtorch.world.shapes._shape import _Shape
from woodtorch.world.solids._box import _box
from woodtorch.world.solids.solid import Solid


class Box(_Shape):
    """Anything box-shaped, such as a cupboard, a chimney breast or a radiator."""

    def __init__(self, width: Number, depth: Number, height: Number, position=(0.0, 0.0, 0.0), turn: Number = 0.0) -> None:
        self._place(width, depth, height, position, turn)

    def _upright(self) -> Solid:
        zero = torch.zeros_like(self.width)
        return _box((zero, zero, zero), (self.width, self.depth, self.height))
