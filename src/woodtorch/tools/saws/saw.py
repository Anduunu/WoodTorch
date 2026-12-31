from pathlib import Path

import torch

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.board import Board, cot_degrees
from woodtorch.operation import Operation
from woodtorch.tools.tool import Tool


class Saw(Tool):
    """Base class for tools that cut straight through a board.

    ``kerf`` is the width of the cut in millimetres, measured square to the blade.
    ``by_hand`` says whether the saw moves and the wood is held still. With a machine, the
    wood moves instead.
    """

    by_hand: bool = True

    def __init__(self, kerf: Number, *, cad: str | Path | None = None, label: str = "", **sizes: float) -> None:
        super().__init__(cad=cad, label=label, **sizes)
        (self._kerf,) = as_tensors(kerf)
        require((self._kerf > 0) & self._kerf.isfinite(), "Saw kerf must be positive and finite")
        self._kerf_input = kerf

    @property
    def kerf(self) -> torch.Tensor:
        return self._kerf

    def cut(self, board: Board, at: Number, angle: Number = 90.0) -> tuple[Board, Board]:
        """Cut through ``board`` and return ``(piece, offcut)``.

        ``piece`` measures exactly ``at`` along the reference edge, so the whole
        kerf comes out of the offcut. ``angle`` follows the convention in
        ``Board``. The recorded operation is ``"saw_cut"`` with params
        ``(at, angle, kerf)``.
        """
        # Convert the original kerf so that a plain number follows the board's dtype.
        at, angle, kerf = as_tensors(at, angle, self._kerf_input, like=board.length)
        require((angle > 0) & (angle < 180), "Cut angle must be between 0 and 180 degrees")

        # An angled blade removes more than its kerf along the edge.
        kerf_along_edge = kerf / torch.sin(torch.deg2rad(angle))
        offcut_length = board.length - at - kerf_along_edge

        piece_far = at + board.width * (cot_degrees(angle) - cot_degrees(board.start_angle))
        offcut_far = offcut_length + board.width * (
            cot_degrees(board.end_angle) - cot_degrees(angle)
        )
        fits = (at > 0) & (piece_far > 0) & (offcut_length > 0) & (offcut_far > 0)
        require(fits, "Cut must pass through both long edges and leave wood on each side")

        operation = Operation("saw_cut", (board,), (at, angle, kerf))
        shared = {"width": board.width, "thickness": board.thickness, "wood": board.wood}
        piece = Board._from_operation(
            operation, 0, length=at, start_angle=board.start_angle, end_angle=angle, **shared
        )
        offcut = Board._from_operation(
            operation, 1, length=offcut_length, start_angle=angle, end_angle=board.end_angle, **shared
        )
        return piece, offcut
