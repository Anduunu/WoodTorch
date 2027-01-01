from __future__ import annotations

from woodtorch.board import Board


def _refuse_laps(board: Board) -> None:
    """Keep L-shaped boards out of projects until the instructions can explain and draw them."""
    if board.laps or board.slots:
        raise ValueError(
            "A project can't use a board with a lap in it yet, because there are no instructions for cutting one. "
            "Lay one board on the other instead, then join them with glue and screws"
        )
