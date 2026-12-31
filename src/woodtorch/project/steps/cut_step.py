from __future__ import annotations

from dataclasses import dataclass

from woodtorch.board import Board
from woodtorch.holding import Hold
from woodtorch.project.name_together import name_together
from woodtorch.project.steps.source import Source
from woodtorch.tools import Clamp, Saw


@dataclass(frozen=True, eq=False)
class CutStep:
    """Cut the same piece one or more times. ``name`` is ``None`` for waste.

    ``hold`` is how the wood is held for the first one. The same tools can hold it for them all.
    It is ``None`` for a machine, because then the wood moves.
    """

    saw: Saw
    sources: tuple[Source, ...]  # In the order they are used.
    piece: Board
    name: str | None
    hold: Hold | None

    @property
    def board(self) -> Board:
        """The first board to cut."""
        return self.sources[0].board

    @property
    def clamps(self) -> tuple[Clamp, ...]:
        """What holds the wood. Some may not be in the toolbox, in which case ``missing_tools`` says so."""
        return self.hold.clamps if self.hold else ()

    @property
    def times(self) -> int:
        return sum(source.times for source in self.sources)

    @property
    def stock(self) -> str:
        """The names of the boards, such as "shelf board 1 to 5"."""
        return name_together([source.stock for source in self.sources])
