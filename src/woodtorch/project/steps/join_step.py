from __future__ import annotations

from dataclasses import dataclass

from woodtorch.project.steps.connection import Connection
from woodtorch.project.steps.mirror import Mirror
from woodtorch.project.steps.repeat import Repeat
from woodtorch.tools import Clamp


@dataclass(frozen=True, eq=False)
class JoinStep:
    """Join a part to one or more others at once.

    ``rounds`` has one entry, or one for each copy in a repeated block. Each has one
    group of connections, or two in a mirrored block.

    ``clamps`` are those used at the same time, if anything is glued. If there is only one but
    two are needed, each joint is clamped and screwed in turn.
    """

    rounds: tuple[tuple[tuple[Connection, ...], ...], ...]
    mirror: Mirror | None
    repeat: Repeat | None
    note: str
    section: str
    clamps: tuple[Clamp, ...] = ()

    @property
    def connections(self) -> tuple[Connection, ...]:
        return tuple(c for sides in self.rounds for side in sides for c in side)

    @property
    def rows(self) -> list[list[tuple[Connection, ...]]]:
        """The groups of connections made at the same time, in the order they are made.

        There is one row, or two if the sides of a mirrored block are done separately.
        Sides that share the top part, such as a shelf, are done at once.
        """
        together = all(c.a == sides[0][0].a for sides in self.rounds for side in sides for c in side)
        if together:
            return [[sum(sides, ()) for sides in self.rounds]]
        return [list(row) for row in zip(*self.rounds)]
