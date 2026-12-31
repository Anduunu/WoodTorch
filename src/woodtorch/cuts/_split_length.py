from __future__ import annotations

import torch
from torch import Tensor

from woodtorch._tensors import require
from woodtorch.board import Board, cot_degrees


def _split_length(board: Board, at: Tensor, angle: Tensor, kerf: Tensor, measured_from: str) -> tuple[dict, dict]:
    """What a cut across the board changes in the piece and the offcut."""
    # An angled blade removes more than its kerf along the edge.
    kerf_along_edge = kerf / torch.sin(torch.deg2rad(angle))
    rest = board.length - at - kerf_along_edge
    if measured_from == "start":
        piece, offcut = {"length": at, "end_angle": angle}, {"length": rest, "start_angle": angle}
    else:
        piece, offcut = {"length": at, "start_angle": angle}, {"length": rest, "end_angle": angle}

    fits = (at > 0) & (rest > 0)
    for part in (piece, offcut):
        start, end = part.get("start_angle", board.start_angle), part.get("end_angle", board.end_angle)
        fits = fits & (part["length"] + board.width * (cot_degrees(end) - cot_degrees(start)) > 0)
    require(fits, "Cut must pass through both long edges and leave wood on each side")
    return piece, offcut
