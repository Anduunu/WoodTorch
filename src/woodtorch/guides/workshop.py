from __future__ import annotations

from collections.abc import Sequence

from woodtorch.board import Board
from woodtorch.guides.words.letter import letter
from woodtorch.project import Connection, CutStep, JoinStep, Project, held_together


class Workshop:
    """What the guides need to know, including what has been joined so far."""

    def __init__(self, project: Project) -> None:
        project.check()
        self.project = project
        self.tools = project.toolbox
        # Letters follow the order in which pieces are cut.
        named = [
            s for _, s in project.build_order() if isinstance(s, CutStep) and s.name is not None
        ]
        self.pieces = {letter(i): step for i, step in enumerate(named)}
        self._letters = {step.piece: key for key, step in self.pieces.items()}
        # Then the pieces that tasks make.
        self.made = {letter(len(named) + i): piece for i, piece in enumerate(project.made.values())}
        self._letters |= {piece.board: key for key, piece in self.made.items()}
        self.kit = project.kit
        self._links: list[tuple[str, str]] = []
        self.shapes: dict = {}  # Each kind of piece as it is drawn, and each picture, so that they are only made once.
        self.scenes: dict = {}

    def letter_of(self, piece: Board) -> str:
        return self._letters[piece]

    def letter(self, part: str) -> str:
        return self._letters[self.project.parts[part].board]

    def finish(self, step: JoinStep) -> None:
        self._links += [(c.a, c.b) for c in step.connections]

    def joined_to(self, *names: str, also: Sequence[Connection] = ()) -> set[str]:
        """These parts and everything already fixed to them. ``also`` adds more joints."""
        return held_together(names, [*self._links, *((c.a, c.b) for c in also)])
