from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.board import Board
from woodtorch.cuts.cut import Cut


def cut_along_grain(board: Board, cut: Cut) -> Tensor:
    """How far a cut goes along the grain, which is 0 for a cut across the board."""
    longest = torch.maximum(board.length, board.far_length)
    return torch.zeros_like(longest) if cut.measured_from in ("start", "end") else longest
