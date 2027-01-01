from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.board import Board
from woodtorch.cuts.cut import Cut
from woodtorch.cuts.cut_depth import cut_depth


def cut_along_grain(board: Board, cut: Cut) -> Tensor:
    """How far a cut goes along the grain, which is 0 for a cut across the board."""
    if cut.depth is not None and cut.into in ("start", "end"):
        return cut_depth(board, cut)
    longest = torch.maximum(board.length, board.far_length)
    return torch.zeros_like(longest) if cut.direction == "across" else longest
