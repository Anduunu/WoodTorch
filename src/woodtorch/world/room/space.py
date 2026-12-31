from __future__ import annotations

from woodtorch._tensors import Number, as_tensors

WALLS = ("back", "right")


class Space:
    """A box-shaped hole in a wall, such as an alcove. As deep as the wall, it's a window.

    ``from_corner`` is the distance from the corner of the room to the nearest side, and
    ``up`` is the height of its bottom above the floor.
    """

    def __init__(
        self, wall: str, *, from_corner: Number, up: Number, width: Number, height: Number, depth: Number
    ) -> None:
        if wall not in WALLS:
            raise ValueError(f"Unknown wall {wall!r}. Choose from: {', '.join(WALLS)}")
        self.wall = wall
        self.from_corner, self.up, self.width, self.height, self.depth = as_tensors(
            from_corner, up, width, height, depth
        )
