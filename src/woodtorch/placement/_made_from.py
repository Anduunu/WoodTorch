from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor

if TYPE_CHECKING:
    from woodtorch.placement.placed_board import PlacedBoard


def _made_from(part: PlacedBoard) -> tuple[Tensor, ...]:
    board = part.board
    return (
        part.position, part.rotation, board.length, board.width, board.thickness, board.start_angle, board.end_angle,
        *(size for lap in board.laps for size in (lap.length, lap.depth)),
    )
