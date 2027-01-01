from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace

import torch
from torch import Tensor

from woodtorch._tensors import Number, require
from woodtorch.board import Board
from woodtorch.clamping import Solid, clamps_needed, find_spot, lying, shared_area
from woodtorch.connections import Glue, Joint, Screw, combine_glue_and_screws
from woodtorch.cuts import Cut
from woodtorch.holding import find_hold, nowhere_to_hold, ways_to_hold
from woodtorch.placement import PlacedBoard, contacts
from woodtorch.jobs import Kit
from woodtorch.project._refuse_laps import _refuse_laps
from woodtorch.project.held_together import held_together
from woodtorch.project.name_together import name_together
from woodtorch.project.point import Point
from woodtorch.project.steps.connection import Connection
from woodtorch.project.steps.cut_step import CutStep
from woodtorch.project.steps.join_step import JoinStep
from woodtorch.project.steps.mirror import Mirror
from woodtorch.project.steps.repeat import Repeat
from woodtorch.project.steps.piece import Piece
from woodtorch.project.steps.source import Source
from woodtorch.project.steps.supply import Supply
from woodtorch.project.steps.task import Task
from woodtorch.tools import CLAMPS, Clamp, Saw, Toolbox, rank_saws


class Project:
    """A list of steps.

    Record joins in the order you would do them. Cuts can be recorded at any time:
    ``build_order`` moves each one to just before its piece is needed. Matching pieces
    recorded as one cut, with ``times``, are all cut together. Tasks, which say in words what
    must result, stay in the order that they are recorded.

    Seen from the front, x runs from left to right, y from front to back and z
    upwards.
    """

    def __init__(self, name: str, toolbox: Toolbox | None = None) -> None:
        self.name = name
        self.toolbox = toolbox or Toolbox()
        self.stock: dict[str, Board] = {}
        self.parts: dict[str, PlacedBoard] = {}
        self.steps: list[CutStep | JoinStep | Task] = []
        self.saw: Saw | None = None  # For tasks. Cuts say which saw they use.
        self.made: dict[str, Piece] = {}
        self.supplies: list[Supply] = []
        self._stock_of: dict[Board, str] = {}
        self._mirror: Mirror | None = None
        self._repeat: Repeat | None = None
        self._section = ""

    def section(self, title: str) -> None:
        """Start a new part of the build, such as "Make the frames"."""
        self._section = title

    def add_stock(self, name: str, board: Board, count: int | None = None) -> Board | list[Board]:
        """Add a board to the shopping list and return it.

        With ``count``, add that many alike, called "``name`` 1", "``name`` 2" and so on,
        and return a list. Give the whole list to ``cut``, which works out which to use.
        """
        _refuse_laps(board)
        if count is None:
            names, boards = [name], [board]
        else:
            if count < 1:
                raise ValueError("There must be at least one board")
            names = [f"{name} {i + 1}" for i in range(count)]
            boards = [
                Board(
                    board.length, board.width, board.thickness, board.wood,
                    start_angle=board.start_angle, end_angle=board.end_angle,
                )
                for _ in names
            ]
        for one in names:
            if one in self.stock:
                raise ValueError(f"There is already a board called {one!r}")
        for one, new in zip(names, boards):
            self.stock[one] = new
            self._stock_of[new] = one
        return board if count is None else boards

    def cut(
        self,
        saw: Saw | Sequence[Saw],
        board: Board | Sequence[Board],
        at: Number,
        angle: Number = 90.0,
        *,
        name: str | None,
        times: int = 1,
    ) -> tuple[Board, Board | list[Board]]:
        """Cut one or more identical pieces and return ``(piece, offcut)``.

        Give a list of boards to cut pieces from each in turn, starting the next when one
        is too short. What is left of them all is then returned as a list, in the same
        order. Use ``name=None`` to trim off waste, which is done to every board in a list.

        Give a list of saws to use the easiest one for this cut, as ``rank_saws`` says.

        For a hand saw, the wood must be held in two places for every cut, so the last of a board
        can be too short to use.
        """
        if isinstance(at, Cut):
            raise ValueError(
                "A project can only cut across a board through its top for now, because there are no instructions "
                "for other cuts yet. Give the distance and angle instead of a Cut"
            )
        boards = [board] if isinstance(board, Board) else list(board)
        if not boards or any(one not in self._stock_of for one in boards):
            raise ValueError("Add this board with add_stock before cutting it")
        if times < 1:
            raise ValueError("A cut must be made at least once")
        if name is not None and any(step.name == name for step in self.cuts):
            raise ValueError(f"There is already a piece called {name!r}")
        for one in boards[1:]:
            if one.wood.name != boards[0].wood.name:
                raise ValueError("Pieces cut together must come from boards of the same wood")
            for size in ("width", "thickness"):
                require(
                    torch.isclose(getattr(one, size), getattr(boards[0], size)),
                    f"Pieces cut together must come from boards of the same {size}",
                )
        cut = Cut("top", "start", at, angle)
        if not isinstance(saw, Saw):
            saws = list(saw)
            if not saws:
                raise ValueError("Give at least one saw to cut with")
            # If none can make the cut, the first says why.
            saw = next((one for one, _ in rank_saws(saws, boards[0], cut)), saws[0])
        pieces: list[Board] = []
        sources: list[Source] = []
        left = list(boards)
        ways, held, too_short = ways_to_hold(self.toolbox), [], False
        wanted = times * len(boards) if name is None else times
        for index, one in enumerate(boards):
            before = len(pieces)
            while len(pieces) < (before + times if name is None else times):
                whole = left[index]
                try:
                    piece, left[index] = saw.cut(left[index], at, angle)
                except ValueError:
                    if not pieces and one is boards[-1]:
                        raise  # Not even one can be cut.
                    break
                held.append(whole)
                if saw.by_hand and find_hold(whole, cut, ways[0]) is None:
                    # Use the first way that can hold the wood for all of these cuts.
                    able = [way for way in ways[1:] if all(find_hold(one_held, cut, way) for one_held in held)]
                    if not able:
                        if not pieces and one is boards[-1]:
                            raise ValueError(nowhere_to_hold(cut))
                        held.pop()
                        left[index], too_short = whole, True
                        break
                    ways = able
                pieces.append(piece)
            if len(pieces) > before:
                sources.append(Source(self._stock_of[one], one, left[index], len(pieces) - before))
        if len(pieces) < wanted:
            raise ValueError(
                f"There is only enough wood for {len(pieces)} of these {wanted} pieces. Use another "
                "board, or a longer one. "
                + ("The last of a board can be too short to hold while you saw it" if too_short
                   else "The saw also turns a little of the wood into sawdust")
            )
        for other in pieces[1:]:
            require(
                torch.isclose(other.start_angle, pieces[0].start_angle),
                "Repeated pieces would differ, because the board's end is at another angle. "
                "Trim the end to the same angle first",
            )
        for source in sources:
            self._stock_of[source.offcut] = source.stock
        self.steps.append(CutStep(saw, tuple(sources), pieces[0], name, find_hold(held[0], cut, ways[0]) if saw.by_hand else None))
        return pieces[0], left[0] if isinstance(board, Board) else left

    def make(self, name: str, board: Board, count: int = 1) -> Board:
        """Record a kind of piece that tasks make, and return it. Every one of them must then be placed.

        It may have laps, because the tasks say how to cut them. ``check`` refuses a piece that no task makes.
        """
        if name in self.made:
            raise ValueError(f"There is already a piece called {name!r}")
        self.made[name] = Piece(name, board, count)
        return board

    def do(self, task: Task) -> None:
        """Add a step that is described by what must result. See ``Task``."""
        if any(task.name == one.name for one in self.tasks):
            raise ValueError(f"There is already a task called {task.name!r}")
        if self._mirror is not None or self._repeat is not None:
            raise ValueError("A task can't be repeated or mirrored like a join. Say how many times to do it in the task")
        self.steps.append(replace(task, section=self._section))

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

    @contextmanager
    def repeated(self, times: int, *, by: Point) -> Iterator[None]:
        """Repeat everything in this block for a row of matching parts, such as shelves.

        Record the first one, with a name ending in " 1". The others are called "shelf 2",
        "shelf 3" and so on. Each is moved by ``by``, which is x, y and z, from the one
        before. They are joined in that order, so go upwards to leave room for the tools.

        This can be used with ``mirrored``, in either order. The other side is then a
        mirror image of the whole row.
        """
        if self._repeat is not None:
            raise ValueError("Repeated blocks can't be placed inside each other")
        if times < 1:
            raise ValueError("A block must be done at least once")
        if len(by) != 3:
            raise ValueError("Say how far each one is from the last with three numbers: x, y and z")
        self._repeat = Repeat(times, tuple(by)) if times > 1 else None
        try:
            yield
        finally:
            self._repeat = None

    def place(
        self,
        name: str,
        board: Board,
        position: Point,
        rotation: torch.Tensor | None = None,
    ) -> None:
        """Say where a part goes in the finished piece."""
        if not any(piece.board is board for piece in self.made.values()):
            _refuse_laps(board)
        new = {name: PlacedBoard(board, position, rotation)}
        mirror, repeat = self._mirror, self._repeat
        if repeat is not None:
            if not repeat.applies_to(name):
                raise ValueError('Names in this repeated block must end with " 1", such as "shelf 1"')
            first = new[name]
            for copy in range(1, repeat.times):
                new[repeat.rename(name, copy)] = first.moved(repeat.move((0.0, 0.0, 0.0), copy))
        if mirror is not None:
            if not mirror.applies_to(name):
                raise ValueError(f"Names in this mirrored block must start with {mirror.side!r}")
            for one, part in list(new.items()):
                new[mirror.rename(one)] = part.mirrored(mirror.axis, mirror.at)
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

        Every glued joint must be clamped, because the parts slide on wet glue. So a clamp
        must be able to reach it, or this raises ``ValueError``.
        """
        tops, unders = ([x] if isinstance(x, str) else list(x) for x in (a, b))
        if not tops or not unders or min(len(tops), len(unders)) != 1:
            raise ValueError("Join one part to one or more others")
        if (screw is None) != (len(at) == 0):
            raise ValueError("Give both a screw and the points where screws go, or neither")
        if glue is None and screw is None:
            raise ValueError("Choose glue, screws or both")
        mirror, repeat = self._mirror, self._repeat
        if mirror is not None and not any(mirror.applies_to(name) for name in (*tops, *unders)):
            raise ValueError(f"Neither part is on the {mirror.side} side, so nothing is mirrored")
        if repeat is not None and not any(repeat.applies_to(name) for name in (*tops, *unders)):
            raise ValueError('Neither part has a name ending with " 1", so nothing is repeated')
        rounds: list[tuple[tuple[Connection, ...], ...]] = []
        links = [(c.a, c.b) for step in self.joins for c in step.connections]
        for copy in range(1 if repeat is None else repeat.times):
            names, points = (tops, unders), at
            if repeat is not None:
                names = [[repeat.rename(name, copy) for name in group] for group in names]
                points = [repeat.move(point, copy) for point in at]
            sides = [self._connect_all(*names, glue, screw, points)]
            if mirror is not None:
                names = [[mirror.rename(name) for name in group] for group in names]
                sides.append(self._connect_all(*names, glue, screw, [mirror.reflect(p) for p in points]))
            if glue is not None:
                for side in sides:
                    self._check_glue_can_be_spread(side, links)
            links += [(c.a, c.b) for side in sides for c in side]
            rounds.append(tuple(sides))
        step = JoinStep(tuple(rounds), mirror, repeat, note, self._section)
        if glue is not None:
            step = replace(step, clamps=self._choose_clamps(step))
        self.steps.append(step)

    def _connect_all(self, tops, unders, glue, screw, points) -> tuple[Connection, ...]:
        pairs = [(a, b) for a in tops for b in unders]
        sides = {pair: self._meeting(*pair) for pair in pairs}
        chosen: dict[tuple[str, str], list[Joint]] = {pair: [] for pair in pairs}
        if len(pairs) == 1:
            chosen[pairs[0]] = [screw.join(*sides[pairs[0]], at=point) for point in points]
        else:
            # Give each screw to the pair of parts that it passes through.
            for point in points:
                for pair in pairs:
                    joint = screw.join(*sides[pair], at=point)
                    if screw.crosses(joint):
                        chosen[pair].append(joint)
                        break
                else:
                    raise ValueError("A screw misses every place where these parts meet")
        for (a, b), own in chosen.items():
            if glue is None and not own:
                raise ValueError(f"No screw joins {a!r} to {b!r}")
        return tuple(self._connect(*pair, glue, sides[pair], own) for pair, own in chosen.items())

    @staticmethod
    def _check_glue_can_be_spread(side: tuple[Connection, ...], links: list[tuple[str, str]]) -> None:
        """Glue needs a loose part, so that the faces can be reached. ``links`` are already made."""
        for connection in side:
            if connection.b in held_together([connection.a], links):
                raise ValueError(
                    f"{connection.a!r} and {connection.b!r} are already held in place, so glue "
                    "can't be spread between them. Join them in the same step as the parts that "
                    "hold them, by giving a list"
                )

    def _choose_clamps(self, step: JoinStep) -> tuple[Clamp, ...]:
        """Everything held by glue must be clamped until it sets, so find clamps that can do it.

        If the toolbox doesn't have them, these are what to get, and ``missing_tools`` says so.
        """
        layouts, suited, missed = list(self._clamping_layouts(step)), [], None
        at_once = max(clamps_needed(len(layout[0])) for layout in layouts)

        def out_of_reach(clamp: Clamp) -> Connection | None:
            return next((c for c in (self._out_of_reach(clamp, *layout) for layout in layouts) if c), None)

        for clamp in self.toolbox.clamps:
            if out_of_reach(clamp) is None:
                if clamp.count >= at_once:
                    return (clamp,) * at_once
                suited.append(clamp)
        if suited:
            # One each of two kinds will do. If there is only one in all, try moving it along.
            both = tuple(clamp for clamp in suited for _ in range(clamp.count))[:at_once]
            enough = len(both) == at_once or all(self._can_take_turns(both[0], *layout) for layout in layouts)
            return both if enough else (suited[0],) * at_once
        for clamp in CLAMPS:
            missed = out_of_reach(clamp)
            if missed is None:
                return (clamp,) * at_once
        clamps = (*self.toolbox.clamps, *CLAMPS)
        reach, opens = max(c.reach for c in clamps), max(c.opens for c in clamps)
        raise ValueError(
            f"A clamp can't reach the glued joint between {missed.a!r} and {missed.b!r}. Glue is slippery "
            f"until it sets, so it must be clamped. Join them within about {reach:.0f} mm of an edge, where "
            f"the wood is less than {opens:.0f} mm thick in all and nothing is in the way, or use only screws"
        )

    @staticmethod
    def _can_take_turns(clamp: Clamp, group: Sequence[Connection], places: Sequence[tuple], screws: Sequence[Sequence], solids: Sequence[Solid]) -> bool:
        """Whether one clamp is enough, because a screw can go in beside it before it moves to the next joint."""
        ready = 0
        for place, points in zip(places, screws):
            spot = find_spot(*place, solids, (), points, clamp=clamp)
            ready += spot is not None and any(spot.clear_of(point) for point in points)
        return ready >= clamps_needed(len(group))

    @staticmethod
    def _out_of_reach(clamp: Clamp, group: Sequence[Connection], places: Sequence[tuple], screws: Sequence[Sequence], solids: Sequence[Solid]) -> Connection | None:
        """A joint that this clamp is needed for but can't hold, if there is one."""
        missed = [c for c, place in zip(group, places) if find_spot(*place, solids, clamp=clamp, any_will_do=True) is None]
        return missed[0] if len(group) - len(missed) < clamps_needed(len(group)) else None

    def _clamping_layouts(self, step: JoinStep) -> Iterator[tuple]:
        """Each group of joints held at once, with where the parts meet, their screws and the wood in the way."""
        links = [(c.a, c.b) for earlier in self.joins for c in earlier.connections]
        for group in (group for row in step.rows for group in row):
            names = sorted(held_together([n for c in group for n in (c.a, c.b)], links))
            links += [(c.a, c.b) for c in group]
            joints = [c.joints[0] for c in group]
            faces = [part.faces[face] for joint in joints for part, face in zip(joint.parts, joint.faces)]
            # A batch has a row for each design, and a clamp must reach in every one.
            shapes = [self.parts[name].corners for name in names] + [face.corners for face in faces]
            shapes += [self._screw_points(c) for c in group] + [-faces[0].normal.unsqueeze(-2)]
            batch = torch.broadcast_shapes(*(shape.shape[:-2] for shape in shapes))
            rows = [shape.detach().double().expand(*batch, -1, -1).reshape(batch.numel(), *shape.shape[-2:]) for shape in shapes]
            for one in zip(*rows):
                turned = lying(one[-1][0]).mT
                corners = {name: shape @ turned for name, shape in zip(names, one)}
                meeting = [shape @ turned for shape in one[len(names) : -1]]
                screws = [list(points) for points in meeting[2 * len(group) :]]
                solids = [Solid.around(shape) for shape in corners.values()]
                yield group, [
                    (shared_area(meeting[2 * i], meeting[2 * i + 1]), corners[c.a][:, 2].max().item(), corners[c.b][:, 2].min().item())
                    for i, c in enumerate(group)
                ], screws, solids

    @staticmethod
    def _screw_points(connection: Connection) -> Tensor:
        """Where a joint's screws cross from one part into the other, as rows of points."""
        if not connection.screws:
            return torch.zeros(0, 3, dtype=torch.float64)
        points = [torch.stack(torch.broadcast_tensors(*screw.params[:3]), -1) for screw in connection.screws]
        return torch.stack(torch.broadcast_tensors(*points), -2)

    def _meeting(self, a: str, b: str) -> tuple[PlacedBoard, str, PlacedBoard, str]:
        """Two parts, each with the name of its face that touches the other."""
        for name in (a, b):
            if name not in self.parts:
                raise ValueError(f"There is no part called {name!r}. Place it first")
        part_a, part_b = self.parts[a], self.parts[b]
        touching = list(contacts(part_a, part_b))
        if len(touching) != 1:
            problem = "don't touch" if not touching else "touch on more than one face"
            raise ValueError(f"{a!r} and {b!r} {problem}, so they can't be joined like this")
        ((face_a, face_b),) = touching
        return part_a, face_a, part_b, face_b

    @staticmethod
    def _connect(a: str, b: str, glue: Glue | None, sides: tuple, screws: list[Joint]) -> Connection:
        joints = [] if glue is None else [glue.join(*sides)]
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
    def tasks(self) -> list[Task]:
        return [step for step in self.steps if isinstance(step, Task)]

    @property
    def kit(self) -> Kit:
        """The tools that tasks can use."""
        return Kit(self.toolbox, self.saw)

    @property
    def joins(self) -> list[JoinStep]:
        return [step for step in self.steps if isinstance(step, JoinStep)]

    def build_order(self) -> list[tuple[str, CutStep | JoinStep | Task]]:
        """Every step with its section, cutting each piece only when it is needed.

        Matching pieces are the exception: a cut is never split up, so needing one of
        them brings forward them all. Boards are cut from one end to the other, so needing
        a piece also brings forward any earlier cuts in the same boards.
        """
        cut_that_made = {step.piece: step for step in self.cuts}
        cut_that_left = {source.offcut: step for step in self.cuts for source in step.sources}
        order: list[tuple[str, CutStep | JoinStep | Task]] = []
        done: set[CutStep] = set()

        def need(cut: CutStep, section: str) -> None:
            if cut in done:
                return
            for source in cut.sources:
                if source.board in cut_that_left:
                    need(cut_that_left[source.board], section)
            done.add(cut)
            order.append((section, cut))

        for join in self.steps:
            if isinstance(join, Task):
                order.append((join.section, join))
            if not isinstance(join, JoinStep):
                continue
            for connection in join.connections:
                for name in (connection.a, connection.b):
                    board = self.parts[name].board
                    if board in cut_that_made:
                        need(cut_that_made[board], join.section)
            order.append((join.section, join))
        return order

    def tips(self) -> list[str]:
        """Ways to make the project simpler. None of them has to be followed."""
        tips = []
        alike: dict[tuple, list[str]] = {}
        for step in self.cuts:
            if step.name is not None:
                piece = step.piece
                sizes = (piece.length, piece.width, piece.thickness, piece.start_angle, piece.end_angle)
                key = piece.wood.name, *(str(size.detach().round(decimals=1).tolist()) for size in sizes)
                alike.setdefault(key, []).append(step.name)
        for names in alike.values():
            if len(names) > 1:
                tips.append(
                    f"{name_together(names)} are the same size but are cut separately, which makes the "
                    "instructions longer. Make them with one cut, repeated, so that they are all cut at once."
                )
        cut = {source.stock for step in self.cuts for source in step.sources}
        cut |= {name for task in self.tasks for name in task.stock}
        spare = [name for name in self.stock if name not in cut]
        if spare and cut:
            tips.append(f"Nothing is cut from {name_together(spare)}, so there is no need to buy so much wood.")
        return tips

    def check(self) -> None:
        """Raise ``ValueError`` if pieces are missing, spare or never joined."""
        used = [part.board for part in self.parts.values()]
        for step in self.cuts:
            count = sum(board is step.piece for board in used)
            if step.name is not None and count != step.times:
                raise ValueError(f"{step.name!r} is cut {step.times} times but used {count} times")
        pieces = [step.piece for step in self.cuts]
        joined = {name for step in self.joins for c in step.connections for name in (c.a, c.b)}
        makes = {name for task in self.tasks for name in task.makes}
        for name, piece in self.made.items():
            count = sum(board is piece.board for board in used)
            if count != piece.count:
                raise ValueError(f"{name!r} is made {piece.count} times but used {count} times")
            if name not in makes:
                raise ValueError(f"No task says how to make {name!r}")
        pieces += [piece.board for piece in self.made.values()]
        joined |= {name for task in self.tasks for name in task.adds}
        for name, part in self.parts.items():
            if not any(part.board is piece for piece in pieces):
                raise ValueError(f"{name!r} was never cut from a board in this project")
            if name not in joined:
                raise ValueError(f"{name!r} is never joined to anything")
