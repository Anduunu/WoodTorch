from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True, eq=False)
class Clash:
    """Two things in the same place. ``depth`` is how far one goes into the other, in mm."""

    part: str
    other: str
    depth: Tensor
