from __future__ import annotations

from collections.abc import Iterable

from woodtorch.board import Board
from woodtorch.connections import Advice
from woodtorch.cuts import Cut, Practicality
from woodtorch.tools.saws.saw import Saw


def rank_saws(saws: Iterable[Saw], board: Board, cut: Cut) -> list[tuple[Saw, Advice]]:
    """The saws that can make a cut, easiest first, each with its advice.

    A saw that suits the cut comes before one that finds it hard. After that, ``Saw.convenience``
    decides. Saws that are as easy as each other stay in the order given.

    This is only about the saws. ``holding`` says whether the wood can be held for one used by hand.
    """
    able = [(saw, advice) for saw in saws if (advice := saw.advice(board, cut)).worst is not Practicality.IMPOSSIBLE]
    return sorted(able, key=lambda one: (one[1].worst, one[0].convenience[cut.direction]), reverse=True)
