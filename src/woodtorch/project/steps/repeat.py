from __future__ import annotations

from dataclasses import dataclass

from woodtorch.project.point import Point


@dataclass(frozen=True, eq=False)
class Repeat:
    """Work done on the first of a row of matching parts, then on each of the others."""

    times: int
    by: Point  # From each one to the next.

    def applies_to(self, name: str) -> bool:
        return name.endswith(" 1")

    def rename(self, name: str, copy: int) -> str:
        """Change the number at the end of a name. Shared parts keep their name."""
        return f"{name[:-1]}{copy + 1}" if self.applies_to(name) else name

    def move(self, point: Point, copy: int) -> Point:
        return tuple(v + copy * step for v, step in zip(point, self.by))
