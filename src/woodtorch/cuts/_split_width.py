from __future__ import annotations

from torch import Tensor

from woodtorch._tensors import require
from woodtorch.board import Board, cot_degrees


def _split_width(board: Board, at: Tensor, angle: Tensor, kerf: Tensor, measured_from: str) -> tuple[dict, dict]:
    """What a cut along the board changes in the piece and the offcut."""
    rest = board.width - at - kerf
    require((at > 0) & (rest > 0), "Cut must leave wood on each side, so measure less than the board's width less the kerf")

    # If the ends slope, the length depends on how far across the board you measure it.
    lean = cot_degrees(board.end_angle) - cot_degrees(board.start_angle)
    if measured_from == "reference_edge":
        return {"width": at}, {"width": rest, "length": board.length + (at + kerf) * lean}
    return {"width": at, "length": board.length + (board.width - at) * lean}, {"width": rest}
