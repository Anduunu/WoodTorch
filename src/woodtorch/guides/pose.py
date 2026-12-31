from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True, eq=False)
class Pose:
    """How the piece lies while it is worked on."""

    rotation: Tensor
    shift: Tensor

    def __call__(self, points: Tensor) -> Tensor:
        return points.detach().double() @ self.rotation.mT + self.shift
