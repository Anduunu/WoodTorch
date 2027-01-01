from __future__ import annotations

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.board import DIMENSION, OPPOSITE, Board
from woodtorch.cuts._split_length import _split_length
from woodtorch.cuts._split_part_way import _split_part_way
from woodtorch.cuts._split_thickness import _split_thickness
from woodtorch.cuts._split_width import _split_width
from woodtorch.cuts.cut import Cut
from woodtorch.cuts.cut_depth import cut_depth
from woodtorch.operation import Operation

_WAYS = {
    "start": _split_length, "end": _split_length,
    "reference_edge": _split_width, "far_edge": _split_width,
    "bottom": _split_thickness, "top": _split_thickness,
}


def split(board: Board, cut: Cut, kerf: Number) -> tuple[Board, Board | None]:
    """Cut ``board`` and return ``(piece, offcut)``.

    ``piece`` is the side that isn't waste. It is exactly the size asked for, so the whole kerf
    comes out of ``offcut``. Both keep their faces' names, and their grain still runs along their
    length.

    If the cut stops part way, nothing falls off and ``offcut`` is ``None``, unless it meets
    another that did the same.

    The recorded operation is ``"saw_cut"``, with params ``(at, angle, kerf, depth)`` and faces
    ``(into, measured_from, waste)``. For a cut right through, ``depth`` is how far that was.
    """
    # A plain number follows the board's dtype.
    at, angle, kerf = as_tensors(cut.at, cut.angle, kerf, like=board.length)
    require((angle > 0) & (angle < 180), "Cut angle must be between 0 and 180 degrees")
    if not cut.can_be_angled:
        require(
            angle == 90,
            f"A cut into the {cut.into}, measured from the {cut.measured_from}, can't be at an angle yet. "
            "Leave the angle out, or cut across the board through its top",
        )
    operation = Operation("saw_cut", (board,), (at, angle, kerf, cut_depth(board, cut)), (cut.into, cut.measured_from, cut.waste))
    if cut.depth is not None:
        return _split_part_way(board, cut, operation)
    if board.laps or board.slots:
        raise ValueError("A board with a lap in it can't be sawn through yet. Cut it to size first, then cut its laps")
    keep = OPPOSITE[cut.waste]
    size = at if keep == cut.measured_from else getattr(board, DIMENSION[keep]) - at
    sizes = _WAYS[keep](board, size, angle, kerf, keep)
    same = {
        "length": board.length, "width": board.width, "thickness": board.thickness, "wood": board.wood,
        "start_angle": board.start_angle, "end_angle": board.end_angle,
    }
    piece, offcut = (
        Board._from_operation(operation, index, **{**same, **changed}) for index, changed in enumerate(sizes)
    )
    return piece, offcut
