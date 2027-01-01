from __future__ import annotations

from woodtorch.board import Board, Lap
from woodtorch.operation import Operation


def cut_lap(board: Board, lap: Lap) -> Board:
    """Cut a block out of one end of ``board``, and return the L-shaped board that is left.

    Two boards with laps that match make a half-lap joint. What is left is exactly the size
    asked for. The saw's kerf comes out of the block, which is all waste.

    This says what is cut, not how. There are several ways, and each ends with a chisel, so they
    all leave the same shape.

    The recorded operation is ``"lap"``, with params ``(length, depth)`` and faces ``(end, into)``.
    """
    # TODO: Choose how a lap is cut, the way ``rank_saws`` chooses a saw. The ways are in order, with what each needs
    # and where that came from, in docs/half-laps.md. It needs a chisel in the toolbox first.
    whole = {
        "length": board.length, "width": board.width, "thickness": board.thickness, "wood": board.wood,
        "start_angle": board.start_angle, "end_angle": board.end_angle,
    }
    # Made once to convert and check the sizes, which the operation then records.
    made = Board(**whole, laps=(*board.laps, lap)).laps[-1]
    operation = Operation("lap", (board,), (made.length, made.depth), (made.end, made.into))
    return Board._from_operation(operation, 0, **whole, laps=(*board.laps, made))
