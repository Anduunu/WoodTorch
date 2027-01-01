from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from woodtorch.clamping import ClampSpot
from woodtorch.tools import Clamp, Workbench


@dataclass(frozen=True, eq=False)
class Hold:
    """Where the bench and clamps go to hold a board still, which lies with its corner at the origin.

    ``middle`` is the centre of the bench's top. ``sideways`` means that the bench is turned a
    quarter turn, so that its length runs across the board. ``pegs`` is how far along the board
    each pair of pegs is, if the bench grips it.

    ``upright`` is for a board that stands in the bench's jaws instead, for a cut into its end.
    It is how far the board sticks out above the top, in millimetres.
    """

    bench: Workbench
    middle: Tensor
    sideways: bool = False
    pegs: tuple[float, ...] = ()
    spots: tuple[ClampSpot, ...] = ()
    upright: float | None = None

    @property
    def clamps(self) -> tuple[Clamp, ...]:
        return tuple(spot.clamp for spot in self.spots)
