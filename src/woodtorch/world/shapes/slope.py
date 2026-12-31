from __future__ import annotations

import torch

from woodtorch._tensors import Number
from woodtorch.world.shapes._shape import _Shape
from woodtorch.world.solids._prism import _prism
from woodtorch.world.solids.solid import Solid


class Slope(_Shape):
    """A wedge that rises from nothing at the front to full height at the back.

    Upside down, it is a sloping ceiling that comes down towards the back.
    """

    def __init__(
        self, width: Number, depth: Number, height: Number, position=(0.0, 0.0, 0.0),
        turn: Number = 0.0, *, upside_down: bool = False,
    ) -> None:
        self._place(width, depth, height, position, turn)
        self.upside_down = upside_down

    def _upright(self) -> Solid:
        zero, d, h = torch.zeros_like(self.width), self.depth, self.height
        outline = [(zero, h), (d, zero), (d, h)] if self.upside_down else [(zero, zero), (d, zero), (d, h)]
        return _prism([(zero, y, z) for y, z in outline], [(self.width, y, z) for y, z in outline])
