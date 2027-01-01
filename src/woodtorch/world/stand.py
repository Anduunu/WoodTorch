from __future__ import annotations

from collections.abc import Mapping

import torch

from woodtorch._tensors import Number, as_tensors
from woodtorch.placement import PlacedBoard, rotation


def stand(
    parts: Mapping[str, PlacedBoard], middle: Number, back: Number, bottom: Number, turn: Number = 0.0
) -> dict[str, PlacedBoard]:
    """Move a finished piece as a whole, without changing the piece itself.

    ``turn`` is in degrees, anticlockwise seen from above. Afterwards, its middle from
    left to right is at ``middle``, its furthest back point at ``back`` and its lowest
    point at ``bottom``.
    """
    if not parts:
        return {}
    like = next(iter(parts.values())).position
    middle, back, bottom, turn = as_tensors(middle, back, bottom, turn, like=like)
    turning = rotation("z", turn).to(like)
    corners = torch.cat([part.solids.flatten(-3, -2) @ turning.mT for part in parts.values()], dim=-2)
    low, high = corners.amin(-2), corners.amax(-2)
    shift = torch.stack(torch.broadcast_tensors(
        middle - (low[..., 0] + high[..., 0]) / 2, back - high[..., 1], bottom - low[..., 2]
    ), -1)
    return {
        name: PlacedBoard(
            part.board, (turning @ part.position.unsqueeze(-1)).squeeze(-1) + shift, turning @ part.rotation
        )
        for name, part in parts.items()
    }
