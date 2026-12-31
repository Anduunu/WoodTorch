from __future__ import annotations

from woodtorch.board import Board
from woodtorch.cuts import Cut
from woodtorch.holding._hold_across import _hold_across
from woodtorch.holding._hold_along import _hold_along
from woodtorch.holding._lines import _lines
from woodtorch.holding.hold import Hold
from woodtorch.holding.way import Way


def find_hold(board: Board, cut: Cut, way: Way) -> Hold | None:
    """Where to put a bench and clamps to hold ``board`` still for ``cut``, or ``None`` if they can't.

    This is for saws that move while the wood stays still. For a batch, every design must be
    held, and the answer is for one of them.
    """
    # TODO: Tools that the wood is moved through, such as a band saw (not Saw.by_hand), need different
    # checks. The wood isn't clamped. Instead, check that it can lie flat on the machine's table, that it is
    # big enough to guide with hands well away from the blade, and that it fits beside and under the machine.
    if cut.into not in ("top", "bottom"):
        return None  # The board would stand up, and a cut right through leaves nothing below it to hold.
    holds = [(_hold_along if line.along else _hold_across)(line, way) for line in _lines(board, cut)]
    return holds[0] if all(holds) else None
