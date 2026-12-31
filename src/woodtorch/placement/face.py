from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from woodtorch._tensors import remembered


@dataclass(frozen=True, eq=False)
class Face:
    """A flat, four-sided face.

    ``corners`` has shape ``(..., 4, 3)``. ``grain`` is a unit vector along the
    wood grain, with shape ``(..., 3)``.
    """

    corners: Tensor
    grain: Tensor

    @remembered(lambda face: (face.corners,))
    def normal(self) -> Tensor:
        """Unit vector pointing out of the wood."""
        first = self.corners[..., 1, :] - self.corners[..., 0, :]
        second = self.corners[..., 2, :] - self.corners[..., 1, :]
        return torch.nn.functional.normalize(torch.linalg.cross(first, second), dim=-1)

    @remembered(lambda face: (face.corners,))
    def inward(self) -> Tensor:
        """Unit vectors in the plane of the face, pointing in from each side: ``(..., 4, 3)``."""
        sides = self.corners.roll(-1, dims=-2) - self.corners
        across = torch.linalg.cross(self.normal.unsqueeze(-2).expand_as(sides), sides)
        return torch.nn.functional.normalize(across, dim=-1)

    @property
    def end_grain(self) -> Tensor:
        """How much the grain runs into the face: 0 is long grain, 1 is end grain."""
        return (self.normal * self.grain).sum(-1).abs()
