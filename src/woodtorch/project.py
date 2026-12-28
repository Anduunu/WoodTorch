"""Records a project as an ordered list of steps, ready to become instructions."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from woodtorch._tensors import Number, require
from woodtorch.board import Board
from woodtorch.connections import Advice, Glue, Joint, Screw, combine_glue_and_screws
from woodtorch.placement import PlacedBoard, contacts
from woodtorch.tools import TenonSaw

Point = Sequence[Number]


@dataclass(frozen=True, eq=False)
class Mirror:
    """Work done on one side, then repeated as a mirror image on the other."""

    side: str
    other_side: str
    axis: str
    at: Number

    def applies_to(self, name: str) -> bool:
        return name.startswith(f"{self.side} ")

    def rename(self, name: str) -> str:
        """Swap the side at the start of a name. Shared parts keep their name."""
        return self.other_side + name[len(self.side) :] if self.applies_to(name) else name

    def reflect(self, point: Point) -> Point:
        index = "xyz".index(self.axis)
        return tuple(2 * self.at - v if i == index else v for i, v in enumerate(point))


@dataclass(frozen=True, eq=False)
class CutStep:
    """Cut the same piece ``times`` times. ``name`` is ``None`` for waste."""

    stock: str
    board: Board
    piece: Board
    name: str | None
    times: int


@dataclass(frozen=True, eq=False)
class Connection:
    """Two named parts joined by glue, screws or both."""

    a: str
    b: str
    joints: tuple[Joint, ...]
    advice: Advice

    @property
    def screws(self) -> tuple[Joint, ...]:
        return tuple(joint for joint in self.joints if joint.kind == "screw")

    @property
    def glued(self) -> bool:
        return any(joint.kind == "glue" for joint in self.joints)


@dataclass(frozen=True, eq=False)
class JoinStep:
    """Join two parts. In a mirrored block there are two connections, one per side."""

    connections: tuple[Connection, ...]
    mirror: Mirror | None
    note: str


class Project:
    """A list of steps, recorded in the order you would do them.

    Seen from the front, x runs from left to right, y from front to back and z
    upwards.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.stock: dict[str, Board] = {}
        self.parts: dict[str, PlacedBoard] = {}
        self.steps: list[CutStep | JoinStep] = []
        self._stock_of: dict[Board, str] = {}
        self._mirror: Mirror | None = None

    def add_stock(self, name: str, board: Board) -> Board:
        """Add a board to the shopping list and return it."""
        if name in self.stock:
            raise ValueError(f"There is already a board called {name!r}")
        self.stock[name] = board
        self._stock_of[board] = name
        return board

    def cut(
        self,
        saw: TenonSaw,
        board: Board,
        at: Number,
        angle: Number = 90.0,
        *,
        name: str | None,
        times: int = 1,
    ) -> tuple[Board, Board]:
        """Cut one or more identical pieces and return ``(piece, offcut)``.

        Use ``name=None`` to trim off waste.
        """
        if board not in self._stock_of:
            raise ValueError("Add this board with add_stock before cutting it")
        if times < 1:
            raise ValueError("A cut must be made at least once")
        if name is not None and any(step.name == name for step in self.cuts):
            raise ValueError(f"There is already a piece called {name!r}")
        stock = self._stock_of[board]
        piece, offcut = saw.cut(board, at, angle)
        if times > 1:
            require(
                torch.isclose(piece.start_angle, piece.end_angle),
                "Repeated pieces would differ, because the board's end is at another angle. "
                "Trim the end to the same angle first",
            )
        for _ in range(times - 1):
            _, offcut = saw.cut(offcut, at, angle)
        self._stock_of[offcut] = stock
        self.steps.append(CutStep(stock, board, piece, name, times))
        return piece, offcut

    @contextmanager
    def mirrored(
        self, side: str = "left", other_side: str = "right", *, axis: str = "x", at: Number
    ) -> Iterator[None]:
        """Repeat everything in this block as a mirror image.

        Part names starting with ``side`` get a twin starting with ``other_side``,
        reflected in the plane where ``axis`` equals ``at``.
        """
        if self._mirror is not None:
            raise ValueError("Mirrored blocks can't be placed inside each other")
        if axis not in ("x", "y", "z"):
            raise ValueError(f"Unknown axis {axis!r}. Choose from: x, y, z")
        self._mirror = Mirror(side, other_side, axis, at)
        try:
            yield
        finally:
            self._mirror = None

    def place(
        self,
        name: str,
        board: Board,
        position: Point,
        rotation: torch.Tensor | None = None,
    ) -> None:
        """Say where a part goes in the finished piece."""
        new = {name: PlacedBoard(board, position, rotation)}
        mirror = self._mirror
        if mirror is not None:
            if not mirror.applies_to(name):
                raise ValueError(f"Names in this mirrored block must start with {mirror.side!r}")
            new[mirror.rename(name)] = new[name].mirrored(mirror.axis, mirror.at)
        for part in new:
            if part in self.parts:
                raise ValueError(f"There is already a part called {part!r}")
        self.parts.update(new)

    def join(
        self,
        a: str,
        b: str,
        *,
        glue: Glue | None = None,
        screw: Screw | None = None,
        at: Sequence[Point] = (),
        note: str = "",
    ) -> None:
        """Join two parts where they touch.

        Screws go through ``a`` into ``b`` at each point in ``at``.
        """
        if (screw is None) != (len(at) == 0):
            raise ValueError("Give both a screw and the points where screws go, or neither")
        if glue is None and screw is None:
            raise ValueError("Choose glue, screws or both")
        mirror = self._mirror
        connections = [self._connect(a, b, glue, screw, at)]
        if mirror is not None:
            if not (mirror.applies_to(a) or mirror.applies_to(b)):
                raise ValueError(f"Neither part is on the {mirror.side} side, so nothing is mirrored")
            points = [mirror.reflect(point) for point in at]
            connections.append(
                self._connect(mirror.rename(a), mirror.rename(b), glue, screw, points)
            )
        self.steps.append(JoinStep(tuple(connections), mirror, note))

    def _connect(self, a, b, glue, screw, points) -> Connection:
        for name in (a, b):
            if name not in self.parts:
                raise ValueError(f"There is no part called {name!r}. Place it first")
        part_a, part_b = self.parts[a], self.parts[b]
        touching = list(contacts(part_a, part_b))
        if len(touching) != 1:
            problem = "don't touch" if not touching else "touch on more than one face"
            raise ValueError(f"{a!r} and {b!r} {problem}, so they can't be joined like this")
        ((face_a, face_b),) = touching
        sides = (part_a, face_a, part_b, face_b)
        joints = [] if glue is None else [glue.join(*sides)]
        screws = [screw.join(*sides, at=point) for point in points]
        if joints and screws:
            advice = combine_glue_and_screws(joints[0].advice, [s.advice for s in screws])
        elif joints:
            advice = joints[0].advice
        else:
            advice = min((s.advice for s in screws), key=lambda one: one.worst)
        return Connection(a, b, tuple(joints + screws), advice)

    @property
    def cuts(self) -> list[CutStep]:
        return [step for step in self.steps if isinstance(step, CutStep)]

    @property
    def joins(self) -> list[JoinStep]:
        return [step for step in self.steps if isinstance(step, JoinStep)]

    def check(self) -> None:
        """Raise ``ValueError`` if pieces are missing, spare or never joined."""
        used = [part.board for part in self.parts.values()]
        for step in self.cuts:
            count = sum(board is step.piece for board in used)
            if step.name is not None and count != step.times:
                raise ValueError(f"{step.name!r} is cut {step.times} times but used {count} times")
        pieces = [step.piece for step in self.cuts]
        joined = {name for step in self.joins for c in step.connections for name in (c.a, c.b)}
        for name, part in self.parts.items():
            if not any(part.board is piece for piece in pieces):
                raise ValueError(f"{name!r} was never cut from a board in this project")
            if name not in joined:
                raise ValueError(f"{name!r} is never joined to anything")
