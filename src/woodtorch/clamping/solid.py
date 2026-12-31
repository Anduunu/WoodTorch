from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from woodtorch.clamping.outline import outline


@dataclass(frozen=True, eq=False)
class Solid:
    """Something in the way: its outline from above, and its lowest and highest points."""

    outline: Tensor
    low: float
    high: float

    @classmethod
    def around(cls, corners: Tensor) -> Solid:
        return cls(outline(corners), corners[:, 2].min().item(), corners[:, 2].max().item())
