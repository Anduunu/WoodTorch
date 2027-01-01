from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from woodtorch.board.opposite import OPPOSITE


@dataclass(frozen=True, eq=False)
class Slot:
    """What a saw leaves when it stops part way: a gap as wide as its kerf.

    It is ``depth`` deep from the face ``into``, and runs the whole way across that face. Its
    two sides are ``near`` and ``far`` from the face ``measured_from``. ``end`` is the end of
    the board that the cut is for, "start" or "end".
    """

    end: str
    into: str
    measured_from: str
    near: Tensor
    far: Tensor
    depth: Tensor

    def sides_from(self, face: str, size: Tensor) -> tuple[Tensor, Tensor]:
        """How far its two sides are from ``face`` or the one opposite, nearest first. ``size`` is between them."""
        if face == self.measured_from:
            return self.near, self.far
        if face != OPPOSITE[self.measured_from]:
            raise ValueError(f"This slot isn't level with the {face}")
        return size - self.far, size - self.near
