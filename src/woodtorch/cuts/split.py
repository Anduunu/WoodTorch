from __future__ import annotations

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.board import Board
from woodtorch.cuts._split_length import _split_length
from woodtorch.cuts._split_thickness import _split_thickness
from woodtorch.cuts._split_width import _split_width
from woodtorch.cuts.cut import Cut
from woodtorch.operation import Operation

_WAYS = {
    "start": _split_length, "end": _split_length,
    "reference_edge": _split_width, "far_edge": _split_width,
    "bottom": _split_thickness, "top": _split_thickness,
}


def split(board: Board, cut: Cut, kerf: Number) -> tuple[Board, Board]:
    """Cut all the way through ``board`` and return ``(piece, offcut)``.

    ``piece`` is on the side that was measured, and is exactly the size asked for, so the whole
    kerf comes out of ``offcut``. Both keep their faces' names, and their grain still runs along
    their length.

    The recorded operation is ``"saw_cut"``, with params ``(at, angle, kerf)`` and faces
    ``(into, measured_from)``.
    """
    if board.laps:
        raise ValueError("A board with a lap in it can't be sawn through yet. Cut it to size first, then cut its laps")
    # A plain number follows the board's dtype.
    at, angle, kerf = as_tensors(cut.at, cut.angle, kerf, like=board.length)
    require((angle > 0) & (angle < 180), "Cut angle must be between 0 and 180 degrees")
    if not cut.can_be_angled:
        require(
            angle == 90,
            f"A cut into the {cut.into}, measured from the {cut.measured_from}, can't be at an angle yet. "
            "Leave the angle out, or cut across the board through its top",
        )
    sizes = _WAYS[cut.measured_from](board, at, angle, kerf, cut.measured_from)
    operation = Operation("saw_cut", (board,), (at, angle, kerf), (cut.into, cut.measured_from))
    same = {
        "length": board.length, "width": board.width, "thickness": board.thickness, "wood": board.wood,
        "start_angle": board.start_angle, "end_angle": board.end_angle,
    }
    piece, offcut = (
        Board._from_operation(operation, index, **{**same, **changed}) for index, changed in enumerate(sizes)
    )
    return piece, offcut
