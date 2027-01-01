from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True, eq=False)
class Lap:
    """A block missing from one end of a board, which makes it L-shaped. Two saw cuts that meet leave one.

    ``end`` is "start" or "end". The block is missing from the face ``into``, goes ``depth``
    millimetres into it, and is ``length`` millimetres along the board. It always goes the whole
    way across the face.

    What is left has two new faces. The "cheek" is the wide one, level with ``into``, and the
    "shoulder" is the step, square to the board's length.
    """

    end: str
    into: str
    length: Tensor
    depth: Tensor
