from __future__ import annotations

import torch

from woodtorch._tensors import Number
from woodtorch.world.shapes._shape import _Shape
from woodtorch.world.solids._prism import _prism
from woodtorch.world.solids.solid import Solid


class Cylinder(_Shape):
    """An upright round shape, such as a pipe.

    It has 32 flat sides that enclose the true circle, so a clash is never missed.
    """

    SIDES = 32

    def __init__(self, diameter: Number, height: Number, position=(0.0, 0.0, 0.0), turn: Number = 0.0) -> None:
        self._place(diameter, diameter, height, position, turn)

    def _upright(self) -> Solid:
        angles = torch.arange(self.SIDES).to(self.width) * (2 * torch.pi / self.SIDES)
        radius = self.width / 2
        reach = radius / torch.cos(angles[1] / 2)
        flat = [(radius + reach * torch.cos(a), radius + reach * torch.sin(a)) for a in angles]
        zero = torch.zeros_like(self.height)
        return _prism([(x, y, zero) for x, y in flat], [(x, y, self.height) for x, y in flat])
