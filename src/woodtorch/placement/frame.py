from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from woodtorch._tensors import Number
from woodtorch.board import Board
from woodtorch.placement._as_point import _as_point
from woodtorch.placement.placed_board import PlacedBoard


@dataclass(frozen=True, eq=False)
class Frame:
    """Three directions to measure in, such as along a wall, into it and up. It makes matching parts easy to place on every side of something.

    ``axes`` has the directions as columns. They must be at right angles, and turn like x, y and z do.
    """

    origin: Tensor
    axes: Tensor

    @classmethod
    def of(cls, origin: Sequence[Number] | Tensor, *axes: Sequence[Number] | Tensor) -> Frame:
        plain = torch.zeros((), dtype=torch.float64)
        return cls(_as_point(origin, plain), torch.stack([_as_point(axis, plain) for axis in axes], -1))

    def put(self, board: Board, low: Sequence[Number] | Tensor, along: int, across: int) -> PlacedBoard:
        """Place a board with its lowest corner at ``low``. ``along`` and ``across`` say which ways its length and width run.

        They count this frame's directions from 1, and are negative for a board that runs backwards.
        """
        one, two = (self.axes[..., abs(way) - 1] * (1 if way > 0 else -1) for way in (along, across))
        turned = torch.stack((one, two, torch.linalg.cross(one, two)), -1)
        lowest = (PlacedBoard(board, rotation=turned).corners @ self.axes).amin(-2)
        return PlacedBoard(board, self._turn(_as_point(low, self.origin) - lowest) + self.origin, turned)

    def point(self, *at: Number) -> Tensor:
        """A point that is this far along each direction."""
        return self.origin + self.way(*at)

    def way(self, *towards: Number) -> Tensor:
        """A direction, or a distance, that is this much along each of these."""
        return self._turn(_as_point(towards, self.origin))

    def _turn(self, point: Tensor) -> Tensor:
        return (self.axes @ point.unsqueeze(-1)).squeeze(-1)
