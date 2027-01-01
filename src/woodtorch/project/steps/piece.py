from __future__ import annotations

from typing import NamedTuple

from woodtorch.board import Board


class Piece(NamedTuple):
    """A kind of piece that tasks make, and how many of it there are. They all share one ``board``."""

    name: str
    board: Board
    count: int
