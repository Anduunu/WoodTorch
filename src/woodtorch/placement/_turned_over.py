from __future__ import annotations

from dataclasses import replace

from woodtorch.board import OPPOSITE, Board


def _turned_over(board: Board) -> Board:
    """The mirror image of a board, with its top and bottom swapped. A plain board is its own."""
    named = [lap.into for lap in board.laps] + [face for slot in board.slots for face in (slot.into, slot.measured_from)]
    if not any(face in ("top", "bottom") for face in named):
        return board
    swap = lambda into: OPPOSITE[into] if into in ("top", "bottom") else into
    same = {
        "length": board.length, "width": board.width, "thickness": board.thickness, "wood": board.wood,
        "start_angle": board.start_angle, "end_angle": board.end_angle,
        "laps": tuple(replace(lap, into=swap(lap.into)) for lap in board.laps),
        "slots": tuple(replace(slot, into=swap(slot.into), measured_from=swap(slot.measured_from)) for slot in board.slots),
    }
    # It is cut in the same way, from the mirror image of the same board.
    made = board.made_by
    operation = replace(made, inputs=tuple(_turned_over(one) for one in made.inputs), faces=tuple(swap(face) for face in made.faces))
    return Board._from_operation(operation, board.output_index, **same)
