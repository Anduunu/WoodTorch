from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from woodtorch._tensors import require
from woodtorch.board.cot_degrees import cot_degrees

if TYPE_CHECKING:
    from woodtorch.board.board import Board


def _check_ends(board: Board) -> None:
    """Refuse laps and slots that leave no whole piece of board between its ends."""
    reach: dict[str, torch.Tensor] = {}
    cuts = [(lap.end, lap.length) for lap in board.laps]
    for slot in board.slots:
        from_end = slot.depth if slot.into == slot.end else slot.sides_from(slot.end, board.length)[1]
        cuts.append((slot.end, from_end))
    for end, distance in cuts:
        reach[end] = torch.maximum(reach[end], distance) if end in reach else distance
    # Sloping ends make one edge shorter, and there must be wood left on both.
    start = reach.get("start", board.width * cot_degrees(board.start_angle))
    end = reach.get("end", -board.width * cot_degrees(board.end_angle))
    near, far = board.length - sum(reach.values()), board.length - end - start
    require((near > 0) & (far > 0), "There isn't enough board for this cut. Make it nearer to the end, or use a longer board")
