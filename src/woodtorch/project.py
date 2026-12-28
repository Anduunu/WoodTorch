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
from woodtorch.tools import TenonSaw, Toolbox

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

    saw: TenonSaw
    stock: str
    board: Board
    piece: Board
    offcut: Board  # What is left after the last of the cuts.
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
    """Join a part to one or more others at once.

    ``sides`` has one group of connections, or two in a mirrored block.
    """

    sides: tuple[tuple[Connection, ...], ...]
    mirror: Mirror | None
    note: str
    section: str

    @property
    def connections(self) -> tuple[Connection, ...]:
        return tuple(connection for side in self.sides for connection in side)


class Project:
    """A list of steps.

    Record joins in the order you would do them. Cuts can be recorded at any time:
    ``build_order`` moves each one to just before its piece is needed.

    Seen from the front, x runs from left to right, y from front to back and z
    upwards.
    """

    def __init__(self, name: str, toolbox: Toolbox | None = None) -> None:
        self.name = name
        self.toolbox = toolbox or Toolbox()
        self.stock: dict[str, Board] = {}
        self.parts: dict[str, PlacedBoard] = {}
        self.steps: list[CutStep | JoinStep] = []
        self._stock_of: dict[Board, str] = {}
        self._mirror: Mirror | None = None
        self._section = ""

    def section(self, title: str) -> None:
        """Start a new part of the build, such as "Make the frames"."""
        self._section = title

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
        self.steps.append(CutStep(saw, stock, board, piece, offcut, name, times))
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
        a: str | Sequence[str],
        b: str | Sequence[str],
        *,
        glue: Glue | None = None,
        screw: Screw | None = None,
        at: Sequence[Point] = (),
        note: str = "",
    ) -> None:
        """Join two parts where they touch.

        Screws go through ``a`` into ``b`` at each point in ``at``. Give a list for
        either ``a`` or ``b`` to join one part to several others in the same step.
        Glue needs this, because it can't be spread between parts already in place.
        """
        tops, unders = ([x] if isinstance(x, str) else list(x) for x in (a, b))
        if not tops or not unders or min(len(tops), len(unders)) != 1:
            raise ValueError("Join one part to one or more others")
        if (screw is None) != (len(at) == 0):
            raise ValueError("Give both a screw and the points where screws go, or neither")
        if glue is None and screw is None:
            raise ValueError("Choose glue, screws or both")
        mirror = self._mirror
        sides = [self._connect_all(tops, unders, glue, screw, at)]
        if mirror is not None:
            if not any(mirror.applies_to(name) for name in (*tops, *unders)):
                raise ValueError(f"Neither part is on the {mirror.side} side, so nothing is mirrored")
            twins = ([mirror.rename(name) for name in names] for names in (tops, unders))
            points = [mirror.reflect(point) for point in at]
            sides.append(self._connect_all(*twins, glue, screw, points))
        if glue is not None:
            for side in sides:
                self._check_glue_can_be_spread(side)
        self.steps.append(JoinStep(tuple(sides), mirror, note, self._section))

    def _connect_all(self, tops, unders, glue, screw, points) -> tuple[Connection, ...]:
        pairs = [(a, b) for a in tops for b in unders]
        if len(pairs) == 1:
            return (self._connect(*pairs[0], glue, screw, points),)
        # Give each screw to the pair of parts that it passes through.
        chosen: dict[tuple[str, str], list[Point]] = {pair: [] for pair in pairs}
        for point in points:
            for pair in pairs:
                (joint,) = self._connect(*pair, None, screw, [point]).joints
                if screw.crosses(joint):
                    chosen[pair].append(point)
                    break
            else:
                raise ValueError("A screw misses every place where these parts meet")
        for (a, b), own in chosen.items():
            if glue is None and not own:
                raise ValueError(f"No screw joins {a!r} to {b!r}")
        return tuple(
            self._connect(a, b, glue, screw if own else None, own)
            for (a, b), own in chosen.items()
        )

    def _check_glue_can_be_spread(self, side: tuple[Connection, ...]) -> None:
        """Glue needs a loose part, so that the faces can be reached."""
        links = [(c.a, c.b) for step in self.joins for c in step.connections]
        for connection in side:
            found, waiting = set(), [connection.a]
            while waiting:
                name = waiting.pop()
                found.add(name)
                waiting += [y for x, y in links if x == name and y not in found]
                waiting += [x for x, y in links if y == name and x not in found]
            if connection.b in found:
                raise ValueError(
                    f"{connection.a!r} and {connection.b!r} are already held in place, so glue "
                    "can't be spread between them. Join them in the same step as the parts that "
                    "hold them, by giving a list"
                )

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

    def build_order(self) -> list[tuple[str, CutStep | JoinStep]]:
        """Every step with its section, cutting each piece only when it is needed.

        Boards are cut from one end to the other, so needing a piece also brings
        forward any earlier cuts in the same board.
        """
        cut_that_made = {step.piece: step for step in self.cuts}
        cut_that_left = {step.offcut: step for step in self.cuts}
        order: list[tuple[str, CutStep | JoinStep]] = []
        done: set[CutStep] = set()

        def need(cut: CutStep, section: str) -> None:
            if cut in done:
                return
            if cut.board in cut_that_left:
                need(cut_that_left[cut.board], section)
            done.add(cut)
            order.append((section, cut))

        for join in self.joins:
            for connection in join.connections:
                for name in (connection.a, connection.b):
                    board = self.parts[name].board
                    if board in cut_that_made:
                        need(cut_that_made[board], join.section)
            order.append((join.section, join))
        return order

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
