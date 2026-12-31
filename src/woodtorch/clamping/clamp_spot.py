from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from woodtorch.clamping._distance import _distance
from woodtorch.tools import Clamp

_DRILL_ROOM = 34.0  # The middle of a clamp's arm must be this far from a screw, or the drill hits it.


@dataclass(frozen=True, eq=False)
class ClampSpot:
    """Where a clamp holds a joint. ``point`` is on the underside, for the lower jaw."""

    point: Tensor
    inwards: Tensor
    gap: float
    on_bench: bool
    clamp: Clamp

    def clear_of(self, screw: Tensor) -> bool:
        """Whether there is room to drill here with the clamp on."""
        return bool(_distance(self.point[None, :2], self.inwards[:2], screw[:2], self.clamp) >= _DRILL_ROOM)
