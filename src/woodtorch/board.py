"""Boards and their geometry."""

from __future__ import annotations

import torch
from torch import Tensor

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.operation import Operation
from woodtorch.wood import Wood, as_wood


def cot_degrees(angle: Tensor) -> Tensor:
    radians = torch.deg2rad(angle)
    return torch.cos(radians) / torch.sin(radians)


class Board:
    """A flat board with straight ends, which may be angled. Never modified.

    Dimensions are in millimetres. Seen from above, the reference edge runs along
    x from 0 to ``length``, and the far edge is ``width`` away in y. An end's
    angle, in degrees, is measured from the +x direction: 90 is square, and less
    than 90 leans towards +x at the far edge.

    Parameters may be tensors of any shapes that broadcast together, giving a
    batch of boards.
    """

    def __init__(
        self,
        length: Number,
        width: Number,
        thickness: Number,
        wood: Wood | str,
        *,
        start_angle: Number = 90.0,
        end_angle: Number = 90.0,
    ) -> None:
        self._length, self._width, self._thickness, self._start_angle, self._end_angle = (
            as_tensors(length, width, thickness, start_angle, end_angle)
        )
        self._wood = as_wood(wood)
        self._made_by: Operation | None = None
        self._output_index = 0

        for name in ("length", "width", "thickness"):
            value = getattr(self, name)
            require((value > 0) & value.isfinite(), f"Board {name} must be positive and finite")
        for name in ("start_angle", "end_angle"):
            value = getattr(self, name)
            require((value > 0) & (value < 180), f"Board {name} must be between 0 and 180 degrees")
        require(self.far_length > 0, "Board ends must not meet or cross")

    @classmethod
    def _from_operation(cls, operation: Operation, index: int, **dimensions) -> Board:
        board = cls(**dimensions)
        board._made_by = operation
        board._output_index = index
        return board

    @property
    def length(self) -> Tensor:
        """Length along the reference edge."""
        return self._length

    @property
    def width(self) -> Tensor:
        return self._width

    @property
    def thickness(self) -> Tensor:
        return self._thickness

    @property
    def start_angle(self) -> Tensor:
        return self._start_angle

    @property
    def end_angle(self) -> Tensor:
        return self._end_angle

    @property
    def wood(self) -> Wood:
        return self._wood

    @property
    def made_by(self) -> Operation | None:
        """The operation that made this board, or ``None`` for a new board."""
        return self._made_by

    @property
    def output_index(self) -> int:
        """Which output of ``made_by`` this board is."""
        return self._output_index

    @property
    def far_length(self) -> Tensor:
        """Length along the edge opposite the reference edge."""
        lean = cot_degrees(self.end_angle) - cot_degrees(self.start_angle)
        return self.length + self.width * lean

    @property
    def volume(self) -> Tensor:
        """Volume in cubic millimetres."""
        return (self.length + self.far_length) / 2 * self.width * self.thickness

    def __repr__(self) -> str:
        def show(value: Tensor) -> str:
            return f"{value.item():g}" if value.numel() == 1 else f"<batch {tuple(value.shape)}>"

        return (
            f"Board(length={show(self.length)}, width={show(self.width)}, "
            f"thickness={show(self.thickness)}, wood={self.wood.name!r}, "
            f"start_angle={show(self.start_angle)}, end_angle={show(self.end_angle)})"
        )
