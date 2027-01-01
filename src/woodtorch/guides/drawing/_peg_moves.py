from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.cad import load_model
from woodtorch.holding import Hold
from woodtorch.mesh import vector


def _peg_moves(hold: Hold, name: str, across: float) -> Tensor:
    """How far to move each triangle of one side's pegs, so that they grip the wood where ``hold`` says."""
    x = load_model(hold.bench.cad)[name].triangles[..., 0] * hold.bench.part_scale(name)[0]
    moves = torch.zeros(len(x), 1, 3, dtype=x.dtype)
    # The model has one peg at each side of the middle.
    left = x.mean(-1) < 0
    for peg, place in zip((left, ~left), sorted(hold.pegs)):
        middle = (x[peg].min().item() + x[peg].max().item()) / 2
        moves[peg] = vector(place - hold.middle[0].item() - middle, across, 0)
    return moves
