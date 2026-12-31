from __future__ import annotations

from torch import Tensor

from woodtorch._tensors import require
from woodtorch.board import Board


def _split_thickness(board: Board, at: Tensor, angle: Tensor, kerf: Tensor, measured_from: str) -> tuple[dict, dict]:
    """What a cut that makes the board thinner changes in the piece and the offcut."""
    rest = board.thickness - at - kerf
    require((at > 0) & (rest > 0), "Cut must leave wood on each side, so measure less than the board's thickness less the kerf")
    return {"thickness": at}, {"thickness": rest}
