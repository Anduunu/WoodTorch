from __future__ import annotations

from dataclasses import dataclass

from woodtorch._tensors import Number

ENDS = ("start", "end")
SIDES = ("top", "bottom", "reference_edge", "far_edge")


@dataclass(frozen=True, eq=False)
class Lap:
    """A block missing from one end of a board, which makes it L-shaped.

    ``end`` is "start" or "end". The block is missing from the face ``into``, goes ``depth``
    millimetres into it, and is ``length`` millimetres along the board. It always goes the whole
    way across the face.

    What is left has two new faces. The "cheek" is the wide one, level with ``into``, and the
    "shoulder" is the step, square to the board's length.
    """

    end: str
    into: str
    length: Number
    depth: Number

    def __post_init__(self) -> None:
        if self.end not in ENDS:
            raise ValueError(f"Unknown end {self.end!r}. Choose from: {', '.join(ENDS)}")
        if self.into not in SIDES:
            raise ValueError(f"A lap can't go into {self.into!r}. Choose from: {', '.join(SIDES)}")
