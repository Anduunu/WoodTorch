from __future__ import annotations

from dataclasses import dataclass

from woodtorch._tensors import Number
from woodtorch.project.point import Point


@dataclass(frozen=True, eq=False)
class Mirror:
    """Work done on one side, then repeated as a mirror image on the other."""

    side: str
    other_side: str
    axis: str
    at: Number

    def applies_to(self, name: str) -> bool:
        return name.startswith(f"{self.side} ")

    def rename(self, name: str) -> str:
        """Swap the side at the start of a name. Shared parts keep their name."""
        return self.other_side + name[len(self.side) :] if self.applies_to(name) else name

    def reflect(self, point: Point) -> Point:
        index = "xyz".index(self.axis)
        return tuple(2 * self.at - v if i == index else v for i, v in enumerate(point))
