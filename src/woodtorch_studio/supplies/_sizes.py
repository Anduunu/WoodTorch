from __future__ import annotations

from woodtorch.board import Board


def _sizes(board: Board) -> tuple[float, float, float]:
    # It doesn't matter which of a design's two smaller sizes is called the width.
    across = sorted((board.width.item(), board.thickness.item()), reverse=True)
    return board.length.item(), across[0], across[1]
