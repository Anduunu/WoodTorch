from __future__ import annotations

from dataclasses import dataclass

from woodtorch.board import Board
from woodtorch.project.name_together import name_together
from woodtorch.project.steps.source import Source
from woodtorch.tools import TenonSaw


@dataclass(frozen=True, eq=False)
class CutStep:
    """Cut the same piece one or more times. ``name`` is ``None`` for waste."""

    saw: TenonSaw
    sources: tuple[Source, ...]  # In the order they are used.
    piece: Board
    name: str | None

    @property
    def board(self) -> Board:
        """The first board to cut."""
        return self.sources[0].board

    @property
    def times(self) -> int:
        return sum(source.times for source in self.sources)

    @property
    def stock(self) -> str:
        """The names of the boards, such as "shelf board 1 to 5"."""
        return name_together([source.stock for source in self.sources])
