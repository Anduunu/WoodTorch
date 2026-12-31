from __future__ import annotations

from dataclasses import dataclass

from woodtorch.board import Board


@dataclass(frozen=True, eq=False)
class Source:
    """One of the boards that a cut is made in, and how many pieces it gives."""

    stock: str
    board: Board
    offcut: Board  # What is left after the last of the cuts.
    times: int
