from __future__ import annotations

from woodtorch.needs import number


def _size(board) -> str:
    sizes = (number(v) for v in (board.length, board.width, board.thickness))
    return " &times; ".join(f"{v:.0f}" for v in sizes) + " mm"
