from __future__ import annotations

from itertools import product

from woodtorch.board import Board
from woodtorch.holding import Steady, hold_steady
from woodtorch.jobs.kit import Kit
from woodtorch.jobs.move import Move
from woodtorch.jobs.picture import Picture
from woodtorch.placement import PlacedBoard

_HELP = {
    "": "", "beside": " Stand an offcut beside it under the same clamps, so that it can't tip.",
    "over": " Lay an offcut over it for the clamps to press on.",
    "bridge": " It is short, so lay a long offcut over it, with a scrap of the same thickness under its other end, and clamp the offcut.",
}


_SMALL = 250.0  # Shorter pieces are too small to see beside a whole bench.
_CLOSE = 110.0  # How much to show around one: enough for the clamps.


def _round(part: PlacedBoard) -> tuple:
    corners = part.corners.detach()
    low, high = (corners.amin(0) - _CLOSE).tolist(), (corners.amax(0) + _CLOSE).tolist()
    return tuple(product(*zip(low, high)))


def _held(board: Board, up: str, at: float, kit: Kit, lying: str) -> tuple[Steady, Move, tuple[str, ...]]:
    """How to hold a piece for a hand saw: where it lies, the move to get it there, and the tools that aren't enough.

    ``lying`` says how to put it down, such as "flat on its side".
    """
    steady = hold_steady(board, up, at, kit.toolbox)
    if steady is None:
        raise ValueError(
            f"A piece {board.length.item():.0f} mm long is too short to hold while it is sawn. Cut it from a longer length, or saw it before the others"
        )
    clamps = steady.hold.clamps
    grip = "Clamp it in two places" if clamps else "Grip it in the jaws of the bench"
    says = f"Lay it {lying}, with the line just past the end of the bench. {grip}.{_HELP[steady.help]}"
    scarce = clamps and "clamp" in kit and sum(clamp.count for clamp in kit.clamps) < len(clamps)
    small = board.length < _SMALL
    move = Move("Hold it", says, Picture(steady=steady, focus=_round(steady.part) if small else ()), ("bench", "clamp") if clamps else ("bench",))
    return steady, move, ("clamp",) if scarce else ()
