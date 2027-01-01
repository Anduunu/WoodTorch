from __future__ import annotations

from woodtorch.board import Board
from woodtorch.cuts import Cut
from woodtorch.holding._hold_across import _hold_across
from woodtorch.holding._hold_along import _hold_along
from woodtorch.holding._hold_upright import _hold_upright
from woodtorch.holding._lines import _lines
from woodtorch.holding.hold import Hold
from woodtorch.holding.way import Way


def find_hold(board: Board, cut: Cut, way: Way) -> Hold | None:
    """Where to put a bench and clamps to hold ``board`` still for ``cut``, or ``None`` if they can't.

    This is for saws that move while the wood stays still. For a batch, every design must be
    held, and the answer is for one of them.

    For a cut that stops part way into an end, the board stands up in jaws.
    """
    # TODO: Tools that the wood is moved through, such as a band saw (not Saw.by_hand), need different
    # checks. These clamp checks don't work for them, because hands push the wood instead of clamps holding it,
    # so for now such cuts aren't checked at all. Before instructions can use one, check:
    # - Fingers: hands stay well away from the blade, and out of line with it, for the whole cut.
    # - Push sticks: when a piece is too small or narrow for that, or near the end of the cut, one is needed. It
    #   should be a tool in the toolbox, in the rules in ``needs`` and in the pictures.
    # - Too small: some pieces can't be cut safely even with a push stick. Refuse them and say what to do instead.
    # - Support: the wood lies flat on the machine's table, and fits beside and under the machine.
    # Take the distances from a cited source, not a guess.
    if cut.depth is not None and cut.into in ("start", "end"):
        return _hold_upright(board, cut, way)
    # TODO: Hold a board on its edge, for a cut that stops part way into one.
    if cut.into not in ("top", "bottom"):
        return None  # The board would stand up, and a cut right through leaves nothing below it to hold.
    holds = [(_hold_along if line.along else _hold_across)(line, way) for line in _lines(board, cut)]
    return holds[0] if all(holds) else None
