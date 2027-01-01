from __future__ import annotations

from dataclasses import replace

from woodtorch.board import OPPOSITE, Board
from woodtorch.operation import Operation


def _turned_over(board: Board) -> Board:
    """The mirror image of a board, with its top and bottom swapped. A plain board is its own."""
    if not any(lap.into in ("top", "bottom") for lap in board.laps):
        return board
    swap = lambda into: OPPOSITE[into] if into in ("top", "bottom") else into
    same = {
        "length": board.length, "width": board.width, "thickness": board.thickness, "wood": board.wood,
        "start_angle": board.start_angle, "end_angle": board.end_angle,
        "laps": tuple(replace(lap, into=swap(lap.into)) for lap in board.laps),
    }
    made = board.made_by
    if made is None or made.kind != "lap":
        return Board(**same)
    # It is cut in the same way, from the mirror image of the same board.
    operation = Operation("lap", (_turned_over(made.inputs[0]),), made.params, (made.faces[0], swap(made.faces[1])))
    return Board._from_operation(operation, board.output_index, **same)
