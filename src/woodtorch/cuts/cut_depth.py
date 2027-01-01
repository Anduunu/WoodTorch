from __future__ import annotations

import torch
from torch import Tensor

from woodtorch._tensors import as_tensors
from woodtorch.board import Board
from woodtorch.cuts.cut import Cut


def cut_depth(board: Board, cut: Cut) -> Tensor:
    """How deep the saw goes, straight in from the face it enters."""
    if cut.depth is not None:
        return as_tensors(cut.depth, like=board.length)[0]
    if cut.into in ("top", "bottom"):
        return board.thickness
    if cut.into in ("reference_edge", "far_edge"):
        return board.width
    return torch.maximum(board.length, board.far_length)
