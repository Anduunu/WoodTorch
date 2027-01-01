from __future__ import annotations

from torch import Tensor

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.board._check_ends import _check_ends
from woodtorch.board.cot_degrees import cot_degrees
from woodtorch.board.dimension import DIMENSION
from woodtorch.board.lap import Lap
from woodtorch.board.slot import Slot
from woodtorch.operation import Operation
from woodtorch.wood import Wood, as_wood


class Board:
    """A flat board with straight ends, which may be angled. Never modified.

    Dimensions are in millimetres. Seen from above, the reference edge runs along
    x from 0 to ``length``, and the far edge is ``width`` away in y. An end's
    angle, in degrees, is measured from the +x direction: 90 is square, and less
    than 90 leans towards +x at the far edge.

    New boards are plain. Saw cuts that stop part way leave ``slots``, and where two meet they
    leave ``laps``, which make the board L-shaped. The sizes are always those of the whole board,
    as if nothing were missing.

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
        self._laps: tuple[Lap, ...] = ()
        self._slots: tuple[Slot, ...] = ()

    @classmethod
    def _from_operation(
        cls, operation: Operation, index: int, *, laps: tuple[Lap, ...] = (), slots: tuple[Slot, ...] = (), **dimensions
    ) -> Board:
        board = cls(**dimensions)
        if laps or slots:
            board._laps, board._slots = laps, slots
            _check_ends(board)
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
    def laps(self) -> tuple[Lap, ...]:
        """Blocks missing from its ends. There is at most one at each end."""
        return self._laps

    @property
    def slots(self) -> tuple[Slot, ...]:
        """Saw cuts that stopped part way, and that nothing has fallen off yet."""
        return self._slots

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
        """Length along the edge opposite the reference edge, as if there were no laps."""
        lean = cot_degrees(self.end_angle) - cot_degrees(self.start_angle)
        return self.length + self.width * lean

    @property
    def volume(self) -> Tensor:
        """Volume in cubic millimetres."""
        volume = (self.length + self.far_length) / 2 * self.width * self.thickness
        for lap in self.laps:
            volume = volume - lap.length * lap.depth * (self.width if lap.into in ("top", "bottom") else self.thickness)
        for slot in self.slots:
            (other,) = {"length", "width", "thickness"} - {DIMENSION[slot.into], DIMENSION[slot.measured_from]}
            volume = volume - (slot.far - slot.near) * slot.depth * getattr(self, other)
        return volume

    def __repr__(self) -> str:
        def show(value: Tensor) -> str:
            return f"{value.item():g}" if value.numel() == 1 else f"<batch {tuple(value.shape)}>"

        laps = ", ".join(f"Lap({one.end!r}, {one.into!r}, length={show(one.length)}, depth={show(one.depth)})" for one in self.laps)
        extra = (f", laps=({laps},)" if laps else "") + (f", slots={len(self.slots)}" if self.slots else "")
        return (
            f"Board(length={show(self.length)}, width={show(self.width)}, "
            f"thickness={show(self.thickness)}, wood={self.wood.name!r}, "
            f"start_angle={show(self.start_angle)}, end_angle={show(self.end_angle)}{extra})"
        )
