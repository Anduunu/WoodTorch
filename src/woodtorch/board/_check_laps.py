from __future__ import annotations

from typing import TYPE_CHECKING

from woodtorch._tensors import require
from woodtorch.board.cot_degrees import cot_degrees

if TYPE_CHECKING:
    from woodtorch.board.board import Board


def _check_laps(board: Board) -> None:
    """Refuse laps that don't fit the board."""
    by_end = {lap.end: lap for lap in board.laps}
    if len(by_end) < len(board.laps):
        raise ValueError("There is already a lap at this end of the board. Each end can only have one")
    for lap in board.laps:
        across = lap.into in ("top", "bottom")
        size, called = (board.thickness, "thickness") if across else (board.width, "width")
        require((lap.length > 0) & lap.length.isfinite(), "A lap's length must be positive and finite")
        require(
            (lap.depth > 0) & (lap.depth < size),
            f"A lap must leave some wood, so its depth must be more than 0 and less than the board's {called}",
        )
        require(
            (getattr(board, f"{lap.end}_angle") - 90).abs() < 1e-6,
            "A lap can only go in a square end for now. Cut this end square first",
        )
    # Sloping ends make one edge shorter, and the laps must leave a whole piece between them on both.
    start = by_end["start"].length if "start" in by_end else board.width * cot_degrees(board.start_angle)
    end = by_end["end"].length if "end" in by_end else -board.width * cot_degrees(board.end_angle)
    near = board.length - sum(lap.length for lap in board.laps)
    far = board.length - end - start
    require((near > 0) & (far > 0), "There isn't enough board for this lap. Make it shorter, or use a longer board")
