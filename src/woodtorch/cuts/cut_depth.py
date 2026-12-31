from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.board import Board
from woodtorch.cuts.cut import Cut


def cut_depth(board: Board, cut: Cut) -> Tensor:
    """How deep the saw goes to cut right through, straight in from the face it enters."""
    if cut.into in ("top", "bottom"):
        return board.thickness
    if cut.into in ("reference_edge", "far_edge"):
        return board.width
    return torch.maximum(board.length, board.far_length)
