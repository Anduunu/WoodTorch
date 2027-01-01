from __future__ import annotations

from dataclasses import dataclass

from woodtorch.jobs.move import Move


@dataclass(frozen=True, eq=False)
class Technique:
    """One way of doing a job. ``lacks`` names tools that aren't good enough, although there is one in the kit."""

    moves: tuple[Move, ...]
    lacks: tuple[str, ...] = ()

    @property
    def tools(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(name for move in self.moves for name in move.tools))
