"""How each type of operation is explained, one small action at a time.

Every operation follows the same pattern, so that a beginner always knows what is
coming: get the parts and tools, prepare, do the work, repeat it if needed, then
check. ``Guide`` enforces that pattern. To explain a new operation, subclass
``Guide`` and add it to ``GUIDES``; for a new way of joining, subclass ``Method``
and add it to ``METHODS``.

Pictures use bench coordinates: x to the right, y away from you, and z upwards
from the top of the bench, or from the floor.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property

import torch
from torch import Tensor

from woodtorch.board import Board, cot_degrees
from woodtorch.cad import load_model
from woodtorch.clamping import (
    ClampSpot, Solid, all_inside, clamps_needed, find_spot, lying, outline, shared_area,
)
from woodtorch.connections import Joint, _depth
from woodtorch.mesh import Mesh, block, hexahedron, join, lathe, screw_mesh, strip, vector
from woodtorch.needs import missing_tools, number, uses_square
from woodtorch.placement import PlacedBoard
from woodtorch.project import Connection, CutStep, JoinStep, Project, held_together
from woodtorch.render import RED_PENCIL, TOWARDS_VIEWER, Arrow, Item, Mark, Measure, Note, Scene, Turn
from woodtorch.tools import Clamp, Tool, Workbench

# The wood being worked on is bright. Everything already done is pale.
BRIGHT, BRIGHT_END = (0.84, 0.69, 0.50), (0.73, 0.56, 0.38)
PALE, PALE_END = (0.96, 0.93, 0.87), (0.90, 0.85, 0.77)
HOLE, TAPE, GLUE = (0.15, 0.15, 0.17), (0.99, 0.85, 0.25), (1.0, 0.99, 0.93)
IDENTITY = torch.eye(3, dtype=torch.float64)
_LEVEL = 5.0  # How closely the heights of two benches must match to share the work.
_WIDEST_GAP = 1000.0  # Between two benches with work across them.
_UNSUPPORTED = 400.0  # How far a board may stick out past a bench before its end needs a rest.


@dataclass(frozen=True, eq=False)
class Action:
    """One small thing to do, with one picture."""

    name: str
    caption: str
    scene: Scene
    tools: tuple[Tool, ...] = ()


@dataclass(frozen=True, eq=False)
class Need:
    """Something to fetch before starting a step."""

    count: int
    label: str
    item: Item


@dataclass(frozen=True, eq=False)
class Card:
    """A complete step, ready to be laid out."""

    title: str
    badge: str
    place: str
    needs: tuple[Need, ...]
    tools: tuple[Tool, ...]
    actions: tuple[Action, ...]
    warning: str = ""
    clamps: tuple[Clamp, ...] = ()  # Those used at the same time.


def mm(value: float) -> str:
    return f"{value:.0f} mm"


def side_name(direction: Tensor) -> str:
    """The side of the finished piece that a direction mostly points to."""
    axis = int(direction.abs().argmax())
    low, high = (("left", "right"), ("front", "back"), ("bottom", "top"))[axis]
    return high if direction[axis] > 0 else low


def axes(x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    """A rotation that turns the x, y and z axes to these directions."""
    return torch.stack((x, y, z), dim=1)


def lean(direction: Tensor, degrees: float) -> Tensor:
    """A rotation that tips the z axis towards a level direction."""
    d = direction / direction.norm()
    angle = math.radians(degrees)
    up = vector(0, 0, 1)
    z = math.cos(angle) * up + math.sin(angle) * d
    y = torch.linalg.cross(up, d)
    return axes(torch.linalg.cross(y, z), y, z)


def tool_item(
    tool: Tool,
    position: Tensor,
    rotation: Tensor = IDENTITY,
    *,
    hide: Sequence[str] = (),
    slide: dict[str, Tensor] | None = None,
) -> Item:
    """A tool's CAD model with its working point at ``position``.

    ``slide`` moves parts of the model whose names start with the given text.
    """
    parts = []
    for label, mesh in load_model(tool.cad).items():
        if label in hide:
            continue
        scale = tool.part_scale(label)
        if scale != (1.0, 1.0, 1.0):
            mesh = replace(mesh, triangles=mesh.triangles * vector(*scale))
        for start, offset in (slide or {}).items():
            if label.startswith(start):
                mesh = mesh.moved(offset)
        parts.append(mesh)
    return Item(join(parts).moved(position, rotation))


def tool_key(tool: Tool) -> object:
    """What makes a tool a separate thing to fetch. Two benches are, even if they are alike."""
    return id(tool) if isinstance(tool, (Workbench, Clamp)) else tool.name


def bench_height(bench: Workbench) -> float:
    """How high the top is above the floor. The model's origin is on its top."""
    low = min(mesh.points[:, 2].min().item() for mesh in load_model(bench.cad).values())
    return -low * bench.model_scale[2]


def level_with(bench: Workbench, benches: Sequence[Workbench]) -> list[Workbench]:
    """The other benches that work can rest on at the same time as this one."""
    height = bench_height(bench)
    return [
        other for other in benches
        if other is not bench and abs(bench_height(other) - height) <= _LEVEL
    ]


def on_benches(benches: Sequence[Workbench]) -> str:
    names = [bench.name for bench in benches]
    if len(names) == 1:
        return f"On the {names[0]}"
    if names[0] == names[1]:
        return f"Across two {names[0]}{'es' if names[0].endswith('ch') else 's'}"
    return f"Across the {names[0]} and the {names[1]}"


def wood(corners: Tensor, label: str = "", *, bright: bool = True) -> Item:
    colours = (BRIGHT, BRIGHT_END) if bright else (PALE, PALE_END)
    return Item(hexahedron(corners, *colours), label, look="wood")


def piece_item(board: Board, label: str = "") -> Item:
    return wood(PlacedBoard(board).corners, label)


def shortened(board: Board) -> Board:
    """A stand-in for a long board that is still recognisable in a small picture."""
    length = min(number(board.length), 6 * number(board.width))
    return Board(length, board.width, board.thickness, board.wood)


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
        self._links: list[tuple[str, str]] = []

    def letter_of(self, piece: Board) -> str:
        return self._letters[piece]

    def letter(self, part: str) -> str:
        return self._letters[self.project.parts[part].board]

    def finish(self, step: JoinStep) -> None:
        self._links += [(c.a, c.b) for c in step.connections]

    def joined_to(self, *names: str, also: Sequence[Connection] = ()) -> set[str]:
        """These parts and everything already fixed to them. ``also`` adds more joints."""
        return held_together(names, [*self._links, *((c.a, c.b) for c in also)])


def letter(index: int) -> str:
    repeats, index = divmod(index, 26)
    return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[index] * (repeats + 1)


class Guide(ABC):
    """Base behaviour for explaining any operation.

    Subclasses fill in the parts of the pattern. They can't change its order, and
    they must always prepare, do something and finish with a check.
    """

    def __init__(self, shop: Workshop, step) -> None:
        self.shop, self.step, self.tools = shop, step, shop.tools

    @abstractmethod
    def title(self) -> str: ...

    @abstractmethod
    def needs(self) -> list[Need]: ...

    @abstractmethod
    def prepare(self) -> list[Action]: ...

    @abstractmethod
    def perform(self) -> list[Action]: ...

    @abstractmethod
    def check(self) -> Action: ...

    def repeat(self) -> list[Action]:
        """How to do the same again, if the step is done more than once."""
        return []

    def badge(self) -> str:
        return ""

    def place(self) -> str:
        """Where to work."""
        return on_benches(self.tools.benches[:1])

    def warning(self) -> str:
        return ""

    def clamps(self) -> tuple[Clamp, ...]:
        """The clamps used at the same time."""
        return ()

    def card(self) -> Card:
        prepare, perform, repeat = self.prepare(), self.perform(), self.repeat()
        if not prepare or not perform:
            raise ValueError(f"{type(self).__name__} must both prepare and perform")
        if bool(self.badge()) != bool(repeat):
            raise ValueError(f"{type(self).__name__} must explain how to repeat the step")
        actions = [*prepare, *perform, *repeat, self.check()]
        tools: dict[object, Tool] = {}
        for action in actions:
            for tool in action.tools:
                tools.setdefault(tool_key(tool), tool)
        return Card(
            self.title(), self.badge(), self.place(), tuple(self.needs()),
            tuple(tools.values()), tuple(actions), self.warning(), self.clamps(),
        )


class CutGuide(Guide):
    """Measure, draw the line, hold the wood, saw, repeat, check."""

    step: CutStep

    def __init__(self, shop: Workshop, step: CutStep) -> None:
        super().__init__(shop, step)
        board, piece = step.board, step.piece
        _, self.rest = step.saw.cut(board, piece.length, piece.end_angle)
        self.width, self.thick = number(board.width), number(board.thickness)
        self.near, self.far = number(piece.length), number(piece.far_length)
        self.start_far = self.width * number(cot_degrees(board.start_angle))
        self.end_far = self.start_far + self.far
        self.square = uses_square(step, self.tools)
        self.waste = step.name is None
        self.bench = self.tools.bench_for_sawing(self.width)
        self.rest_is_longer = number(board.length) - self.near >= self.near
        self.support, self.support_x = self._find_support()
        self.letter = "" if self.waste else shop.letter_of(piece)

    # Pieces of the scene. The board's near corner is at x = 0, y = 0.

    def _wood(self, cut: bool = False) -> list[Item]:
        gap = 0.0 if not cut else 40.0
        board = self.step.board
        kerf = number(board.length) - self.near - number(self.rest.length)
        piece = PlacedBoard(self.step.piece, (-gap, 0, 0)).corners
        rest = PlacedBoard(self.rest, (self.near + kerf, 0, 0)).corners
        return [
            wood(piece, self.letter, bright=not self.waste), wood(rest, bright=self.waste)
        ]

    def _bench_x(self) -> float:
        """The middle of the bench, with the cut just off its end."""
        half = self.bench.top_length / 2
        if self.rest_is_longer:
            return max(self.near, self.end_far) + 30 + half
        return min(self.near, self.end_far) - 30 - half

    def _find_support(self) -> tuple[Workbench | None, float]:
        """A second bench for the far end of a long board, and where its middle goes."""
        if self.bench is None:
            return None, 0.0
        away = 1 if self.rest_is_longer else -1
        tip = number(self.step.board.length) if self.rest_is_longer else 0.0
        end = self._bench_x() + away * self.bench.top_length / 2
        if (tip - end) * away <= _UNSUPPORTED:
            return None, 0.0
        for other in level_with(self.bench, self.tools.benches):
            half = other.top_length / 2
            # Under the end of the board, but clear of the first bench.
            return other, away * max((tip * away) - half, end * away + 40 + half)
        return None, 0.0

    def _bench(self) -> list[Item]:
        """The bench, holding the longer side of the board, and any support for its end."""
        items = self._holding_bench()
        if self.support is not None:
            middle = vector(self.support_x, self.width / 2, 0)
            items.append(tool_item(self.support, middle, hide=("front pegs", "back pegs")))
        return items

    @property
    def clamp(self) -> Clamp | None:
        """For holding the wood on a bench that can't grip it."""
        return self.tools.clamp_for(self.thick + self.bench.top_thickness)

    def clamps(self) -> tuple[Clamp, ...]:
        return () if self.bench.grips(self.width) else (self.clamp,) * len(self._clamped_at())

    def _clamped_at(self) -> list[float]:
        """How far along the wood each clamp goes, with no more clamps than there are."""
        half, x = self.bench.top_length / 2, self._bench_x()
        edge, inwards = (x - half, 1) if self.rest_is_longer else (x + half, -1)
        low, high = (self.near, number(self.step.board.length)) if self.rest_is_longer else (0, self.near)
        places = [edge + inwards * distance for distance in (70, 300)]
        return [along for along in places if low + 15 < along < high - 15][: self.clamp.count]

    def _holding_bench(self) -> list[Item]:
        bench, x = self.bench, self._bench_x()
        if bench.grips(self.width):
            grip = {
                "front pegs": vector(0, -self.width / 2, 0),
                "back pegs": vector(0, self.width / 2, 0),
            }
            return [tool_item(bench, vector(x, self.width / 2, 0), slide=grip)]
        # Without jaws, line the wood up with the front edge and clamp it there.
        items = [tool_item(bench, vector(x, bench.top_width / 2, 0), hide=("front pegs", "back pegs"))]
        clamp, gap = self.clamp, self.thick + bench.top_thickness
        turned = axes(vector(0, 1, 0), vector(-1, 0, 0), vector(0, 0, 1))
        return items + [
            tool_item(
                clamp, vector(along, min(self.width / 2, 60), -bench.top_thickness), turned,
                slide={"upper jaw": vector(0, 0, gap - clamp.model_gap)},
            )
            for along in self._clamped_at()
        ]

    def _focus(self, *extra: Tensor, tight: bool = False) -> list[Tensor]:
        low = min(self.near, self.end_far) - 90 if tight else 0.0
        high = max(self.near, self.end_far) + 90
        corners = [vector(x, y, z) for x in (low, high) for y in (0, self.width) for z in (0, 50)]
        return [*corners, *extra]

    def _measures(self) -> list[Note]:
        z = self.thick
        notes: list[Note] = [
            Measure(vector(0, 0, z), vector(self.near, 0, z), vector(0, -1, 0), mm(self.near))
        ]
        if not self.square:
            notes.append(
                Measure(
                    vector(self.start_far, self.width, z), vector(self.end_far, self.width, z),
                    vector(0, 1, 0), mm(self.far),
                )
            )
        return notes

    def _tape(self) -> list[Item]:
        z, end = self.thick, self.near + 22
        return [
            Item(join([block((-1.5, 3, z - 9), (0, 19, z + 1), TAPE),
                       block((0, 3, z), (end + 2, 19, z + 0.6), TAPE)])),
            tool_item(self.tools.tape, vector(end, 11, z)),
        ]

    def _line(self, start: float = 0.0, end: float = 1.0) -> Item:
        a, b = vector(self.near, 0, self.thick), vector(self.end_far, self.width, self.thick)
        return Item(strip(a + (b - a) * start, a + (b - a) * end, 2.6, 0.4, RED_PENCIL), outline=False, look="colour")

    def _pencil(self, along: float) -> Item:
        x = self.near + (self.end_far - self.near) * along
        tip = vector(x, self.width * along, self.thick)
        return tool_item(self.tools.pencil, tip, lean(vector(1, 0.3, 0), 28))

    # The pattern.

    def place(self) -> str:
        return on_benches([self.bench])

    def title(self) -> str:
        if self.waste:
            return f"Trim the end{'s' if len(self.step.sources) > 1 else ''} of {self.step.stock}"
        return f"Cut {self.step.name} ({self.letter})"

    def badge(self) -> str:
        return f"x{self.step.times}" if self.step.times > 1 else ""

    def needs(self) -> list[Need]:
        return [Need(len(self.step.sources), self.step.stock, piece_item(shortened(self.step.board)))]

    def prepare(self) -> list[Action]:
        tools = self.tools
        if self.square:
            measure = f"Hook the tape on the end. Mark {mm(self.near)}."
            guide = tool_item(tools.square, vector(self.near, 0, self.thick))
            draw = "Hold the square tight against the edge. Draw a line across."
            guide_tool: Tool = tools.square
        else:
            measure = f"Mark {mm(self.near)} on the near edge and {mm(self.far)} on the far edge."
            across = vector(self.end_far - self.near, self.width, 0)
            across = across / across.norm()
            towards_rest = vector(across[1].item(), -across[0].item(), 0)
            middle = vector((self.near + self.end_far) / 2, self.width / 2, self.thick)
            guide = tool_item(
                tools.ruler, middle, axes(-across, towards_rest, vector(0, 0, 1))
            )
            draw = "Join the two marks with a straight line."
            guide_tool = tools.ruler
        ticks = [self._line(0.55, 0.9)] if self.square else [self._line(0, 0.2), self._line(0.8, 1)]
        tape, marker = self._tape(), self._pencil(0.75 if self.square else 0.95)
        return [
            Action(
                "Measure", measure,
                Scene([*self._bench(), *self._wood(), *ticks, *tape, marker], self._measures(),
                      self._focus(tape[1].mesh.points)),
                (tools.tape, tools.pencil),
            ),
            Action(
                "Draw", draw,
                Scene([*self._bench(), *self._wood(), self._line(0, 0.8), guide, self._pencil(0.8)], (),
                      self._focus(guide.mesh.points, tight=True)),
                (guide_tool, tools.pencil),
            ),
        ]

    def perform(self) -> list[Action]:
        tools, bench = self.tools, self.bench
        items = [*self._bench(), *self._wood(), self._line()]
        grips = bench.grips(self.width)
        hold = Action(
            "Hold it",
            ("Grip the wood" if grips else "Clamp the wood")
            + ", with the line just past the end of the bench."
            + (" Rest the far end on your other bench." if self.support is not None else ""),
            Scene(items, (), [vector(*p) for p in self._hold_corners()]),
            (bench, *([self.support] if self.support is not None else []), *([] if grips else [self.clamp])),
        )
        across = vector(self.end_far - self.near, self.width, 0)
        across = across / across.norm()
        level = axes(across, vector(-across[1].item(), across[0].item(), 0), vector(0, 0, 1))
        kerf = number(self.step.saw.kerf) / 2
        middle = vector((self.near + self.end_far) / 2 + kerf, self.width / 2, self.thick * 0.45)
        saw = tool_item(self.step.saw, middle, level @ _tip(8))
        caption = (
            "Saw along the line. Throw the small piece away." if self.waste
            else f"Saw just past the line, so that the whole line stays on {self.letter}."
        )
        cut = Action(
            "Saw", caption,
            Scene([*items, saw], (), self._focus(saw.mesh.points, tight=True)),
            (self.step.saw,),
        )
        return [hold, cut]

    def _hold_corners(self):
        half, away = self.bench.top_length / 2, 1 if self.rest_is_longer else -1
        edge = self._bench_x() - away * half
        inside = edge + away * 2 * half
        if self.support is not None:
            inside = self.support_x + away * self.support.top_length / 2
        ends = (min(edge - 60, inside), max(edge + 60, inside))
        return [(x, y, z) for x in ends for y in (-120, self.width + 120) for z in (-120, 40)]

    def repeat(self) -> list[Action]:
        times, each = self.step.times, [source.times for source in self.step.sources]
        if times < 2:
            return []
        tape = self._tape()
        done = wood(PlacedBoard(self.step.piece, (0, -self.width - 60, 0)).corners, f"{self.letter}#1")
        if max(each) == 1:
            others = "other board" if times == 2 else f"other {times - 1} boards"
            caption = (
                f"Trim the {others} in the same way." if self.waste
                else f"Cut {self.letter} from {'the' if times == 2 else 'each of the'} {others} too."
            )
        else:
            again = "again" if times == 2 else f"until you have {times}"
            caption = f"Cut {self.letter or 'it'} {again}. Always measure from the new end."
            if len(each) > 1:
                caption += " When a board is too short, start the next."
        return [Action(
            "Repeat", caption,
            Scene([*self._wood(), done, *tape], self._measures()[:1],
                  self._focus(tape[1].mesh.points, done.mesh.points)),
            (self.tools.tape,),
        )]

    def check(self) -> Action:
        if self.waste:
            return Action(
                "Check", "The end is now at an angle, ready for the next cut.",
                Scene(self._wood(cut=True), (), self._focus(tight=True)),
            )
        items, spacing = [], self.width + max(25.0, self.width * 0.3)
        for i in range(self.step.times):
            corners = PlacedBoard(self.step.piece, (0, i * spacing, 0)).corners
            items.append(wood(corners, f"{self.letter}#{i}"))
        caption = (
            f"Check that it is {mm(self.near)} long. Write {self.letter} on it."
            if self.step.times == 1
            else f"Hold them side by side. They must be the same length. Write {self.letter} on each."
        )
        return Action("Check", caption, Scene(items, self._measures()[:1]), (self.tools.pencil,))


def _tip(degrees: float) -> Tensor:
    """Tip a saw so that its far end is lower than its handle."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return axes(vector(c, 0, -s), vector(0, 1, 0), vector(s, 0, c))


@dataclass(frozen=True, eq=False)
class Pose:
    """How the piece lies while it is worked on."""

    rotation: Tensor
    shift: Tensor

    def __call__(self, points: Tensor) -> Tensor:
        return points.detach().double() @ self.rotation.mT + self.shift


@dataclass(frozen=True, eq=False)
class Setup:
    """Connections made together, laid out with ``tops`` above ``under``."""

    shop: Workshop
    connections: tuple[Connection, ...]
    pose: Pose
    parts: dict[str, PlacedBoard]
    new: tuple[str, ...]
    places: tuple[tuple[Workbench, float, float], ...]  # Each bench and its middle. Empty if on the floor.
    held_by: tuple[Clamp, ...]  # What holds the joints while the glue is wet, if there is any.
    furniture: tuple[Item, ...] = field(default=())

    @property
    def benches(self) -> tuple[Workbench, ...]:
        return tuple(bench for bench, _, _ in self.places)

    @property
    def tops(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(c.a for c in self.connections))

    @property
    def under(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(c.b for c in self.connections))

    @property
    def top_is_loose(self) -> bool:
        """Whether the top part can be lifted off. If not, the lower part slides out."""
        return self.tops[0] in self.new

    def corners(self, name: str) -> Tensor:
        return self.pose(self.parts[name].corners)

    def items(
        self, *, skip: Sequence[str] = (), move: Sequence[str] = (), by: Tensor | None = None
    ) -> list[Item]:
        """The parts, with this step's in bright colours and labelled."""
        busy = (*self.tops, *self.under)
        items = list(self.furniture)
        for name in self.parts:
            if name in skip:
                continue
            corners = self.corners(name)
            if by is not None and name in move:
                corners = corners + by
            label = f"{self.shop.letter(name)}#{name}" if name in busy else ""
            items.append(wood(corners, label, bright=name in busy))
        return items

    def overlap(self, connection: Connection) -> Tensor:
        """The corners of the area where the two parts meet."""
        joint = connection.joints[0]
        a, b = (
            self.pose(part.faces[face].corners) for part, face in zip(joint.parts, joint.faces)
        )
        return shared_area(a, b)

    def screw_tops(self) -> list[tuple[Joint, Tensor]]:
        """Each screw, with the point where its head ends up."""
        tops = []
        for joint in (s for c in self.connections for s in c.screws):
            point = torch.stack(torch.broadcast_tensors(*joint.params[:3])).detach().double()
            into = joint.parts[0].faces[joint.faces[0]].normal.detach()
            through = _depth(joint.parts[0], point, -into).detach()
            tops.append((joint, self.pose(point - into * through)))
        return tops

    @cached_property
    def _clamping(self) -> tuple[list[tuple[Connection, ClampSpot]], bool]:
        """Which joints to clamp and where, and whether they must hang over the edge of the bench."""
        if not any(joint.kind == "glue" for c in self.connections for joint in c.joints):
            return [], False  # Only wet glue slides about.
        wood_in_the_way = [Solid.around(self.corners(name)) for name in self.parts]
        benches = []
        for bench, x, y in self.places:
            half = vector(bench.top_length / 2, bench.top_width / 2, 0)
            corners = torch.stack([vector(x, y, 0) + half * vector(*sign, 0) for sign in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            benches.append(replace(Solid.around(corners), low=-bench.top_thickness))

        def reached(clamp: Clamp, benches: Sequence[Solid]) -> list[tuple[Connection, ClampSpot]]:
            found = []
            for c in self.connections:
                screws = [point for joint, point in self.screw_tops() if joint in c.joints]
                spot = find_spot(
                    self.overlap(c), self.corners(c.a)[:, 2].max().item(), self.corners(c.b)[:, 2].min().item(),
                    wood_in_the_way, benches, screws, clamp=clamp,
                )
                # Before a clamp can move on, a screw must hold the joint.
                if spot is not None and (not self.takes_turns or any(spot.clear_of(point) for point in screws)):
                    found.append((c, spot))
            return found

        def find(benches: Sequence[Solid]) -> list[tuple[Connection, ClampSpot]]:
            first = reached(self.held_by[0], benches)
            second = first if self.held_by[-1] is self.held_by[0] else reached(self.held_by[-1], benches)
            if clamps_needed(len(self.connections)) == 1:
                return first[:1]
            # The outer two hold the rest.
            pairs = [(a, b) for a in first for b in second if a[0] is not b[0]]
            return list(max(pairs, key=lambda pair: (pair[0][1].point - pair[1][1].point).norm().item(), default=()))

        clamped = find(benches)
        return (clamped, False) if clamped or not benches else (find(()), True)

    @property
    def takes_turns(self) -> bool:
        """Whether there is only one clamp for two joints, so that it holds each of them in turn."""
        return bool(self.held_by) and len(self.held_by) < clamps_needed(len(self.connections))

    @cached_property
    def turns(self) -> list[list[tuple[Connection, ClampSpot]]]:
        """The joints clamped at the same time, each with where its clamp goes."""
        clamped = self._clamping[0]
        if not self.takes_turns:
            return [clamped]

        def hidden(one: tuple[Connection, ClampSpot]) -> bool:
            points = [point for joint, point in self.screw_tops() if joint in one[0].joints and one[1].clear_of(point)]
            return not any(self.in_view(point) for point in points)

        return [[one] for one in sorted(clamped, key=hidden)]  # Start with one that is easy to see.

    @property
    def clamp_spots(self) -> list[ClampSpot]:
        """Where the clamps go first."""
        return [spot for _, spot in self.turns[0]]

    @property
    def hangs_off_bench(self) -> bool:
        return self._clamping[1]

    @cached_property
    def first_screws(self) -> list[int]:
        """Which screws to put in while the clamps are on. The rest are under a clamp.

        Empty if a joint has none, so the glue must set and the clamps come off before drilling.
        """
        tops = self.screw_tops()
        if self.takes_turns:
            return self.screws_in_turn(0)
        free = [i for i, (_, point) in enumerate(tops) if all(spot.clear_of(point) for spot in self.clamp_spots)]
        held = all(any(tops[i][0] in c.joints for i in free) for c in self.connections if c.screws)
        return free if held else []

    def screws_in_turn(self, turn: int) -> list[int]:
        """Which screws hold one joint, so that its clamp can move to the next."""
        ((connection, spot),) = self.turns[turn]
        return [i for i, (joint, point) in enumerate(self.screw_tops()) if joint in connection.joints and spot.clear_of(point)]

    def clamps(self, turn: int = 0) -> list[Item]:
        return [
            tool_item(
                spot.clamp, spot.point,
                axes(spot.inwards, torch.linalg.cross(vector(0, 0, 1), spot.inwards), vector(0, 0, 1)),
                slide={"upper jaw": vector(0, 0, spot.gap - spot.clamp.model_gap)},
            )
            for _, spot in self.turns[turn]
        ]

    def in_view(self, point: Tensor) -> bool:
        """Whether a tool standing at this point can be seen past the wood."""
        steps = torch.linspace(5, 600, 60, dtype=torch.float64)
        line = point + vector(0, 0, 60) + steps[:, None] * vector(*TOWARDS_VIEWER)
        for solid in (Solid.around(self.corners(name)) for name in self.parts):
            level = (line[:, 2] > solid.low) & (line[:, 2] < solid.high)
            if (level & all_inside(solid.outline, line)).any():
                return False
        return True

    def space_above(self, point: Tensor) -> float:
        """Free height above a point before another part gets in the way."""
        space = math.inf
        for name in self.parts:
            corners = self.corners(name)
            low = corners[:, 2].min().item()
            if low > point[2] + 1 and _inside(outline(corners), point):
                space = min(space, low - point[2].item())
        return space


def _inside(shape: Tensor, point: Tensor) -> bool:
    return bool(all_inside(shape, point))


class Method(ABC):
    """How one way of joining is explained. Order matters: glue comes before screws.

    ``prepare`` has whatever is easier before any glue is spread.

    ``later`` has the setups for when the same is done again.
    """

    def __init__(self, setup: Setup, later: Sequence[Setup] = ()) -> None:
        self.setup, self.later, self.tools = setup, later, setup.shop.tools

    @abstractmethod
    def needs(self, step: JoinStep) -> list[Need]: ...

    def prepare(self) -> list[Action]:
        return []

    @abstractmethod
    def actions(self) -> list[Action]: ...

    @abstractmethod
    def check(self) -> str: ...

    def warning(self) -> str:
        return ""


class GlueMethod(Method):
    """Spread the glue, press the parts together, then clamp them, because wet glue is slippery."""

    def needs(self, step: JoinStep) -> list[Need]:
        return []

    def actions(self) -> list[Action]:
        setup = self.setup
        beads, areas, tip = [], [], vector(0, 0, 0)
        for connection in setup.connections:
            area = setup.overlap(connection)
            areas.append(area)
            line = _wavy_line(area)
            beads += [strip(p, q, 5, 2.5, GLUE) for p, q in zip(line, line[1:])]
            tip = line[-1]
        line = join(beads)
        # One body with one face, so that only the edge of the whole line is drawn.
        whole = torch.zeros_like(line.faces)
        bead = Item(replace(line, faces=whole, bodies=whole), look="colour")
        under, tops = _letters(setup.shop, setup.under), _letters(setup.shop, setup.tops)
        if setup.top_is_loose:
            items = setup.items(skip=setup.tops)
            move, by = setup.tops, vector(0, 0, 90)
            arrows = [Arrow(p.mean(0) + by * 0.9, p.mean(0) + by * 0.07) for p in areas]
            press = f"Put {tops} back in place and press down hard."
            pressed = bead
        else:
            # The top is already fixed, so the lower part comes in from the side.
            items = setup.items(skip=[n for n in setup.parts if n not in setup.under])
            corners = torch.cat([setup.corners(n) for n in setup.under])
            low, high = corners.amin(0), corners.amax(0)
            move, by = setup.under, vector(0, -(high[1] - low[1]).item() - 60, 0)
            start = vector(((low[0] + high[0]) / 2).item(), low[1].item() - 50, high[2].item())
            arrows = [Arrow(start, start + vector(0, 60, 0))]
            press = f"Slide {under} back under {tops} and press them together hard."
            pressed = replace(bead, mesh=bead.mesh.moved(by))
        bottle = tool_item(self.tools.glue, tip + vector(0, 0, 3), lean(vector(1, 0.5, 0), 35))
        middle = torch.cat(areas).mean(0)
        around = [middle + vector(x, y, 0) for x in (-120, 120) for y in (-90, 90)]
        return [
            Action(
                "Glue",
                f"Spread a thin wavy line of glue on {under}, only where the parts overlap.",
                Scene([*items, bead, bottle], (), [*around, *areas, bottle.mesh.points]),
                (self.tools.glue,),
            ),
            Action(
                "Press",
                press,
                Scene([*setup.items(move=move, by=by), pressed], arrows,
                      [setup.corners(n) for n in (*setup.tops, *setup.under)]),
            ),
            self._clamp(areas),
        ]

    def _clamp(self, areas: list[Tensor]) -> Action:
        setup, spots = self.setup, self.setup.clamp_spots
        joints = len(setup.connections)
        what = {1: "the joint", 2: "both joints"}.get(joints, "the two outer joints")
        if setup.takes_turns:
            what = "one joint" if joints == 2 else "one of the outer joints"
        if all(spot.on_bench for spot in spots):
            what += " to the bench"
        it = "it" if len(spots) == 1 else "them"
        caption = f"Clamp {what}, so that nothing can slide. Wipe off any extra glue."
        if setup.hangs_off_bench:
            caption += f" Let the wood hang over the edge of the bench to fit {it} on."
        elif not setup.benches and any(spot.point[2] < spot.clamp.lower_jaw for spot in spots):
            caption += f" Lift the wood a little to fit {it} on."
        if not setup.screw_tops():
            caption += f" Leave {it} on until the glue is dry."
        elif not setup.first_screws:
            caption += (
                f" There's no room to drill beside {it}, so leave {it} until the glue sets, "
                f"for as long as the bottle says. Then take {it} off."
            )
        clamps = setup.clamps()
        items = setup.items()[len(setup.furniture) if setup.hangs_off_bench else 0 :]
        around = [area + vector(x, y, 0) for area in areas for x in (-90, 90) for y in (-90, 90)]
        return Action(
            "Clamp", caption, Scene([*items, *clamps], (), [*around, *(item.mesh.points for item in clamps)]),
            tuple(dict.fromkeys(spot.clamp for spot in spots)),
        )

    def check(self) -> str:
        return "There are no gaps in the joint."


def _wavy_line(area: Tensor) -> list[Tensor]:
    """A zigzag that stays inside an area."""
    middle = area.mean(0)
    inner = middle + (area - middle) * 0.72
    size = inner.amax(0) - inner.amin(0)
    along = 0 if size[0] >= size[1] else 1
    low, high = inner[:, along].min().item(), inner[:, along].max().item()
    turns = max(5, min(15, int((high - low) / 9)))
    points = []
    for i in range(turns):
        at = low + (high - low) * (0.02 + 0.96 * i / (turns - 1))
        crossings = []
        for p, q in zip(inner, inner.roll(-1, 0)):
            if (p[along] <= at) != (q[along] <= at):
                t = (at - p[along]) / (q[along] - p[along])
                crossings.append((p + t * (q - p))[1 - along].item())
        across = min(crossings) if i % 2 else max(crossings)
        flat = (at, across) if along == 0 else (across, at)
        points.append(vector(*flat, middle[2].item()))
    return points


def _marks(which: Sequence[int]) -> str:
    """Such as "marks 1, 2 and 4", for the first, second and fourth."""
    *most, last = (str(i + 1) for i in which)
    return f"marks {', '.join(most)} and {last}" if most else f"mark {last}"


class ScrewMethod(Method):
    """Mark each place while the parts are dry, drill pilot holes, then drive the screws."""

    def prepare(self) -> list[Action]:
        return [self._mark()]

    def __init__(self, setup: Setup, later: Sequence[Setup] = ()) -> None:
        super().__init__(setup, later)
        self.tops = setup.screw_tops()
        # Clamps stay on until a screw holds each joint, if there is room to drill.
        self.first = setup.first_screws or list(range(len(self.tops)))
        self.clamps = setup.clamps() if setup.first_screws else []
        # Show one that isn't hidden behind the wood, if there is one.
        self.shown = next((i for i in self.first if setup.in_view(self.tops[i][1])), self.first[0])
        joint = self.tops[0][0]
        self.length, self.diameter = (number(v) for v in joint.params[3:])

    def needs(self, step: JoinStep) -> list[Need]:
        count = sum(len(c.screws) for c in step.connections)
        return [
            Need(count, f"screw {self.diameter:g} x {self.length:g} mm",
                 Item(screw_mesh(self.length, self.diameter)))
        ]

    def _distances(self, joint: Joint, top: Tensor):
        """From a mark to the nearest end and edge of the top part."""
        part, pose = joint.parts[0], self.setup.pose
        turned = pose.rotation @ part.rotation.detach().double()
        origin = pose(part.position)
        along, across, _ = ((top - origin) @ turned).tolist()
        width = number(part.board.width)
        to_start = along - across * number(cot_degrees(part.board.start_angle))
        end = number(part.board.length) + across * number(cot_degrees(part.board.end_angle))
        ends = (to_start, -turned[:, 0], -part.rotation[:, 0]), (end - along, turned[:, 0], part.rotation[:, 0])
        edges = (across, -turned[:, 1], -part.rotation[:, 1]), (width - across, turned[:, 1], part.rotation[:, 1])
        return min(ends, key=lambda e: round(e[0], 3)), min(edges, key=lambda e: round(e[0], 3))

    def _mark(self) -> Action:
        """Measure each mark, unless another one is the same distance in."""
        setup, notes = self.setup, []
        focus = [vector(x, y, 0) + top for _, top in self.tops for x in (-90, 90) for y in (-60, 60)]
        groups: dict[tuple[str, int, int], list[str]] = {}
        marks = [top for _, top in self.tops]
        for count, (joint, top) in enumerate(self.tops, 1):
            (end, end_way, end_side), (edge, edge_way, edge_side) = self._distances(joint, top)
            on = setup.shop.letter(next(c.a for c in setup.connections if joint in c.joints))
            key = on, round(end), round(edge)
            if key not in groups:
                notes += [
                    Measure(top, top + end_way * end, -edge_way, mm(end), gap=26, avoid=marks),
                    Measure(top, top + edge_way * edge, -end_way, mm(edge), gap=26, avoid=marks),
                ]
                focus += [top + end_way * (end + 30), top + edge_way * (edge + 30)]
                groups[key] = [
                    f"On {on}, mark {mm(end)} from the {side_name(end_side)} end and "
                    f"{mm(edge)} from the {side_name(edge_side)} edge."
                ]
            else:
                groups[key].append("")
            notes.append(Mark(top, str(count) if len(self.tops) > 1 else ""))
        texts = [
            text[0] + (
                f" Mark {'both' if len(text) == 2 else f'all {len(text)}'} places the same distance in."
                if len(text) > 1 else ""
            )
            for text in groups.values()
        ]
        return Action(
            "Mark", " ".join(texts),
            Scene(setup.items(), notes, focus),  # Close to the marks, as the part may be long.
            (self.tools.tape, self.tools.pencil),
        )

    def _room(self, needed: float, tool: str) -> str:
        first, later = (
            min((one.space_above(top) for one in setups for _, top in one.screw_tops()), default=math.inf)
            for setups in ([self.setup], self.later)
        )
        space = min(first, later)
        if space >= needed:
            return ""
        start = "Only" if first < needed else "Later ones have only"
        return f" {start} {space:.0f} mm of space above, so use a short {tool}."

    def _close_up(self, tool: Item) -> list[Tensor]:
        top = self.tops[self.shown][1]
        around = [top + vector(x, y, z) for x in (-110, 110) for y in (-70, 70) for z in (-30, 0)]
        return [*around, tool.mesh.points]

    def actions(self) -> list[Action]:
        setup, tools = self.setup, self.tools
        top = self.tops[self.shown][1]
        many = len(self.first) > 1
        hole = lathe([(self.diameter * 0.45, 0), (self.diameter * 0.45, 0.5)], HOLE, 16)
        holes = [Item(hole.moved(self.tops[i][1]), look="colour") for i in self.first if i != self.shown]
        rest = [i for i in range(len(self.tops)) if i not in self.first]
        near = [i for i in rest if (self.tops[i][1] - top).norm() < 200]
        waiting = [Mark(self.tops[i][1], str(i + 1)) for i in near]
        towards_you = axes(vector(0.35, 0.94, 0), vector(-0.94, 0.35, 0), vector(0, 0, 1))
        # The bit is shown part of the way into the wood.
        drill = tool_item(tools.drill, top - vector(0, 0, 14), towards_you)
        stick_out = self.length * 0.45
        screw = Item(screw_mesh(self.length, self.diameter).moved(top + vector(0, 0, stick_out - self.length)))
        driver = tool_item(tools.screwdriver, top + vector(0, 0, stick_out))
        handle = top + vector(0, 0, stick_out + 150)
        them = "each mark" if many else "the mark"
        clamps, off = self.clamps, ""
        if clamps:
            off = f" Then take the clamp{'s' if len(clamps) > 1 else ''} off"
            off += (
                "." if not rest else ", and drill and screw the other mark." if len(rest) == 1
                else f", and drill and screw the other {len(rest)} marks."
            )
        if rest:
            them = f"{_marks(self.first)}, clear of the clamp{'s' if len(clamps) > 1 else ''}"
        if setup.takes_turns:
            off = ""  # It moves to the next joint instead.
        return [
            Action(
                "Drill",
                f"Drill a thin pilot hole {self.length:.0f} mm deep at {them}. Tape on the bit shows when to stop."
                + self._room(tools.drill.length, "drill"),
                Scene([*setup.items(), *clamps, *holes, drill], waiting, self._close_up(drill)),
                (tools.drill,),
            ),
            Action(
                "Screw",
                f"Turn {'each screw' if many else 'the screw'} clockwise until its head is level with the wood."
                + self._room(tools.screwdriver.length + self.length, "screwdriver") + off,
                Scene([*setup.items(), *clamps, *holes, screw, driver], [Turn(handle, 34), *waiting], self._close_up(driver)),
                (tools.screwdriver,),
            ),
            *([self._move_clamp()] if setup.takes_turns else []),
        ]

    def _move_clamp(self) -> Action:
        """With only one clamp, hold the second joint once a screw holds the first."""
        setup = self.setup
        now, clamps = setup.screws_in_turn(1), setup.clamps(1)
        rest = len(self.tops) - len(self.first) - len(now)
        caption = (
            f"Move the clamp to the other {'joint' if len(setup.connections) == 2 else 'outer joint'}. Drill and screw "
            f"{_marks(now)} in the same way. Then take the clamp off"
        )
        caption += f", and drill and screw the other {'mark' if rest == 1 else f'{rest} marks'}." if rest else "."
        around = [self.tops[i][1] + vector(x, y, 0) for i in now for x in (-110, 110) for y in (-90, 90)]
        return Action(
            "Move", caption,
            Scene([*setup.items(), *clamps], [Mark(self.tops[i][1], str(i + 1)) for i in now],
                  [*around, *(item.mesh.points for item in clamps)]),
        )

    def check(self) -> str:
        return "Every screw head is level with the wood."


METHODS: dict[str, type[Method]] = {"glue": GlueMethod, "screw": ScrewMethod}


def _letters(shop: Workshop, names: Sequence[str]) -> str:
    return " and ".join(dict.fromkeys(shop.letter(n) for n in names))


class JoinGuide(Guide):
    """Line the parts up, then follow each method, repeat along the row and on the other side, check.

    ``rows`` has a row of setups, one for each copy, or two rows if the sides are done separately.
    """

    step: JoinStep

    def __init__(self, shop: Workshop, step: JoinStep) -> None:
        super().__init__(shop, step)
        first = step.connections[0]
        done: list[Connection] = []
        self.rows: list[list[Setup]] = []
        for row in step.rows:
            self.rows.append([])
            for group in row:
                self.rows[-1].append(self._lay_out(group, done))
                done += group
        if not all(setup.benches for row in self.rows for setup in row):
            # It gets too big for the bench on the way, so do it all on the floor.
            self.rows = [[replace(one, places=(), furniture=()) for one in row] for row in self.rows]
        self.first = self.rows[0][0]
        kinds = {joint.kind for joint in first.joints}
        unknown = kinds - set(METHODS)
        if unknown:
            raise ValueError(f"There is no guide yet for joining with: {', '.join(unknown)}")
        self.methods = [
            method(self.first, self.rows[0][1:]) for kind, method in METHODS.items() if kind in kinds
        ]

    def _lay_out(self, connections: tuple[Connection, ...], done: Sequence[Connection]) -> Setup:
        """Turn the work so that you press, drill and screw straight down.

        ``done`` has the joints already made in this step.
        """
        shop, joint = self.shop, connections[0].joints[0]
        names = {n for c in connections for n in (c.a, c.b)}
        present = shop.joined_to(*names, also=done)
        # Mirrored sides made separately may not be joined up yet.
        parts = {n: p for n, p in shop.project.parts.items() if n in present}
        up = -joint.parts[0].faces[joint.faces[0]].normal.detach().double()
        rotation = lying(up)
        corners = torch.cat([p.corners for p in parts.values()]).detach().double() @ rotation.mT
        low, high = corners.amin(0), corners.amax(0)
        shift = -(low + high) / 2
        shift[2] = -low[2]
        length, width, height = (high - low).tolist()
        pose = Pose(rotation, shift)
        places = self._choose_benches(parts, pose, (length, width, height))
        furniture = tuple(
            tool_item(bench, vector(x, y, 0), hide=("front pegs", "back pegs")) for bench, x, y in places
        )
        new = tuple(n for n in parts if shop.joined_to(n, also=done) == {n} and n in names)
        return Setup(shop, connections, pose, parts, new, tuple(places), self.step.clamps, furniture)

    def _choose_benches(
        self, parts: dict[str, PlacedBoard], pose: Pose, size: tuple[float, float, float]
    ) -> list[tuple[Workbench, float, float]]:
        """Which benches to work on, and where the middle of each goes. An empty list means the floor."""
        benches, (length, width, height) = self.tools.benches, size
        for bench in benches:
            if bench.fits(length, width, height):
                return [(bench, 0.0, 0.0)]
        for i, first in enumerate(benches):
            if height > first.max_work_height:
                continue
            for second in level_with(first, benches[i + 1 :]):
                # Side by side under wide work, or end to end under long work.
                apart_y = max(width, first.top_width + second.top_width)
                apart_x = max(length, first.top_length + second.top_length)
                beside = [
                    (first, 0.0, (first.top_width - apart_y) / 2), (second, 0.0, (apart_y - second.top_width) / 2),
                ]
                in_line = [
                    (first, (first.top_length - apart_x) / 2, 0.0), (second, (apart_x - second.top_length) / 2, 0.0),
                ]
                overhang = 1.5 if height <= 100 else 1.0  # The same as on one bench.
                shortest, narrowest = min(first.top_length, second.top_length), min(first.top_width, second.top_width)
                if (
                    length <= shortest * overhang
                    and apart_y - first.top_width - second.top_width <= _WIDEST_GAP
                    and self._is_held_up(parts, pose, beside)
                ):
                    return beside
                if (
                    width <= narrowest * overhang
                    and apart_x - first.top_length - second.top_length <= _WIDEST_GAP
                    and self._is_held_up(parts, pose, in_line)
                ):
                    return in_line
        return []

    def _is_held_up(self, parts: dict[str, PlacedBoard], pose: Pose, places) -> bool:
        """Whether everything at the bottom rests on both benches, or is balanced on one.

        Parts that are already joined count as one thing.
        """
        waiting = set(parts)
        while waiting:
            group = self.shop.joined_to(next(iter(waiting))) & set(parts)
            waiting -= group
            low = [c for c in (pose(parts[n].corners) for n in group) if c[:, 2].min() < 1]
            if not low:
                continue  # It lies on top of something else.
            boxes = [(c[c[:, 2] < 1].amin(0).tolist(), c[c[:, 2] < 1].amax(0).tolist()) for c in low]
            everything = torch.cat([pose(parts[n].corners) for n in group])
            middle = ((everything.amin(0) + everything.amax(0)) / 2).tolist()
            touching, balanced = 0, False
            for bench, x, y in places:
                left, right = x - bench.top_length / 2, x + bench.top_length / 2
                front, back = y - bench.top_width / 2, y + bench.top_width / 2
                touching += any(
                    min(b[0], right) - max(a[0], left) > 20 and min(b[1], back) - max(a[1], front) > 20
                    for a, b in boxes
                )
                balanced |= left < middle[0] < right and front < middle[1] < back
            if not balanced and touching < 2:
                return False
        return True

    # The pattern.

    def _plain_name(self, name: str) -> str:
        mirror, repeat = self.step.mirror, self.step.repeat
        for side in (mirror.side, mirror.other_side) if mirror is not None else ():
            name = name.removeprefix(f"{side} ")
        return name[:-2] if repeat is not None and repeat.applies_to(name) else name

    def title(self) -> str:
        def label(names: Sequence[str]) -> str:
            labels = (f"{self._plain_name(n)} ({self.shop.letter(n)})" for n in names)
            return " and ".join(dict.fromkeys(labels))

        setup = self.first
        if setup.top_is_loose or setup.under[0] not in setup.new:
            return f"Join {label(setup.tops)} to {label(setup.under)}"
        return f"Join {label(setup.under)} to {label(setup.tops)}"

    def badge(self) -> str:
        count = sum(len(row) for row in self.rows)
        return "" if count == 1 else f"x{count}{', mirrored' if len(self.rows) > 1 else ''}"

    def clamps(self) -> tuple[Clamp, ...]:
        return tuple(spot.clamp for spot in self.first.clamp_spots)

    def place(self) -> str:
        setup = self.first
        where = on_benches(setup.benches) if setup.benches else "On the floor"
        on_its_side = not setup.benches and setup.pose.rotation[2, 2] < 0.999
        return f"{where}, lying on its side" if on_its_side else where

    def needs(self) -> list[Need]:
        counts: dict[str, int] = {}
        for setup in (one for row in self.rows for one in row):
            for name in setup.new:
                key = self.shop.letter(name)
                counts[key] = counts.get(key, 0) + 1
        needs = [
            Need(n, self.shop.pieces[key].name, piece_item(self.shop.pieces[key].piece, key))
            for key, n in counts.items()
        ]
        return needs + [need for method in self.methods for need in method.needs(self.step)]

    def warning(self) -> str:
        advice = min((c.advice for c in self.step.connections), key=lambda one: one.worst)
        parts = [f"{advice.reason} {advice.fix}"] if advice.fix else []
        return " ".join(parts + ([self.step.note] if self.step.note else []))

    def _line_up(self, setup: Setup) -> tuple[str, Scene]:
        """Say and show where the new parts go."""
        shop, tops, under = setup.shop, setup.tops, setup.under
        on, above, first = _letters(shop, under), _letters(shop, tops), setup.corners(tops[0])
        slides = not setup.top_is_loose and under[0] in setup.new
        caption = f"Slide {on} under {above}." if slides else f"Lay {above} on {on}."
        notes: list[Note] = []
        new_under = [n for n in under if n in setup.new]
        turned = setup.pose.rotation @ setup.parts[tops[0]].rotation.detach().double()
        if new_under:
            # Say where each lower part sits against the first part above it.
            for name in new_under:
                words, more = _describe_level(setup.corners(name), first, setup.pose)
                caption += f" {shop.letter(name)} is {' and '.join(words)} of {shop.letter(tops[0])}."
                notes += more
        elif turned[:, 0].abs().max() > 0.9999:
            old = torch.cat([setup.corners(n) for n in under])
            words, notes = _describe_level(first, old, setup.pose)
            caption += f" {above} is {' and '.join(words)} of {on}."
        else:
            fixed = torch.cat([setup.corners(n) for n in setup.parts if n not in tops])
            words, notes = _describe_sloping(first, fixed, setup.pose)
            caption += f" {words}"
        by = None
        if not notes and setup.top_is_loose:
            # Nothing to measure, so show the part on its way down instead.
            by = vector(0, 0, 110)
            for connection in setup.connections:
                spot = setup.overlap(connection).mean(0)
                notes.append(Arrow(spot + by * 0.95, spot + by * 0.07))
        focus = [setup.corners(n) for n in setup.parts]
        return caption, Scene(setup.items(move=tops, by=by), notes, focus)

    def prepare(self) -> list[Action]:
        caption, scene = self._line_up(self.first)
        if any(isinstance(m, GlueMethod) for m in self.methods):
            caption += " Draw around the joint, so that you can find the place again."
        tools = (self.tools.tape, self.tools.pencil) if any(
            isinstance(n, Measure) for n in scene.notes
        ) else ()
        line_up = Action("Line up", caption, scene, (*self.first.benches, *tools))
        return [line_up, *(action for method in self.methods for action in method.prepare())]

    def perform(self) -> list[Action]:
        return [action for method in self.methods for action in method.actions()]

    def repeat(self) -> list[Action]:
        actions, row = [], self.rows[0]
        if len(row) > 1:
            actions.append(self._along_the_row())
        if len(self.rows) > 1:
            other = self.rows[1]
            scene = self._row_scene(other) if len(other) > 1 else self._line_up(other[0])[1]
            turn = "Turn it over and do" if set(row[-1].parts) & set(other[0].parts) else "Do"
            again = "it all again" if len(other) > 1 else "the same"
            actions.append(Action(
                "Repeat", f"{turn} {again} for the {self.step.mirror.other_side} side. "
                "It is a mirror image, so look carefully.", scene,
            ))
        return actions

    def _shares_a_part(self) -> bool:
        """Whether every copy is joined to the same part, so that you must measure how far apart they go."""
        return not all(map(self.step.repeat.applies_to, (*self.first.tops, *self.first.under)))

    def _along_the_row(self) -> Action:
        row, by = self.rows[0], vector(*map(number, self.step.repeat.by))
        others = "the other one" if len(row) == 2 else f"the other {len(row) - 1}"
        caption, tools = f"Do the same with {others}", ()
        second = row[1]
        if self.first.top_is_loose and not second.top_is_loose and second.under[0] in second.new:
            top = _letters(self.shop, second.tops)
            caption += f", sliding {'it' if len(row) == 2 else 'each one'} under {top}"
        if self._shares_a_part():
            ways = [by * axis for axis in IDENTITY if (by * axis).norm() > 0.5]
            words = " and ".join(f"{mm(way.norm().item())} nearer the {side_name(way)}" for way in ways)
            caption += f". " + (
                f"It goes {words}." if len(row) == 2 else f"Each one goes {words} than the last."
            )
            tools = (self.tools.tape,)
        elif set(self.first.parts) & set(row[-1].parts):
            caption += f". Work from the {side_name(-by)} to the {side_name(by)}."
        else:
            caption += "."
        return Action("Repeat", caption, self._row_scene(row), tools)

    def _row_scene(self, row: list[Setup]) -> Scene:
        """Everything after the first in a row, and how far apart they go."""
        last, repeat = row[-1], self.step.repeat
        shown = replace(last, connections=tuple(
            c for setup in row[1:] for c in setup.connections if {c.a, c.b} <= set(last.parts)
        ))
        name = next(n for n in (*row[0].under, *row[0].tops) if repeat.applies_to(n))
        notes: list[Note] = []
        if self._shares_a_part():
            here, there = last.corners(name).amin(0), last.corners(repeat.rename(name, 1)).amin(0)
            here[2] = there[2] = max(last.corners(n)[:, 2].max().item() for n in last.parts)
            for axis in (0, 1):
                end = here.clone()
                end[axis] = there[axis]
                size = (end - here).norm().item()
                if size > 0.5:
                    away = vector(0, -1, 0) if axis == 0 else vector(-1, 0, 0)
                    notes.append(Measure(here, end, away, mm(size), gap=48))  # Clear of the letters.
        return Scene(shown.items(), notes, [last.corners(n) for n in last.parts])

    def check(self) -> Action:
        caption = " ".join(method.check() for method in self.methods)
        # Show everything as it ends up, side by side if it isn't all joined together yet.
        finished: list[Setup] = []
        for row in reversed(self.rows):
            made = [c for setup in row for c in setup.connections]
            for setup in reversed(row):
                if not any(set(setup.parts) & set(other.parts) for other in finished):
                    connections = tuple(c for c in made if {c.a, c.b} <= set(setup.parts))
                    finished.insert(0, replace(setup, connections=connections))
        items = []
        for index, setup in enumerate(finished):
            corners = torch.cat([setup.corners(n) for n in setup.parts])
            depth = (corners[:, 1].max() - corners[:, 1].min()).item()
            offset = vector(0, -index * (depth + 90), 0)
            for item in setup.items()[len(setup.furniture) :]:
                label = f"{item.label}#{index}" if item.label else ""
                items.append(replace(item, mesh=item.mesh.moved(offset), label=label))
            head = lathe([(self._head(setup), 0), (self._head(setup), 0.6)], (0.86, 0.70, 0.30), 18)
            items += [Item(head.moved(top + offset)) for _, top in self._tops(setup)]
        return Action("Check", caption, Scene(items))

    @staticmethod
    def _tops(setup: Setup):
        return setup.screw_tops()

    @staticmethod
    def _head(setup: Setup) -> float:
        tops = setup.screw_tops()
        return number(tops[0][0].params[4]) if tops else 1.0


def _describe_level(new: Tensor, old: Tensor, pose: Pose) -> tuple[list[str], list[Note]]:
    """Where a part sits against another that points the same way or square to it."""
    new_low, new_high, old_low, old_high = new.amin(0), new.amax(0), old.amin(0), old.amax(0)
    words, notes, top = [], [], max(new_high[2], old_high[2]).item()
    for axis in (0, 1):
        low_side, high_side = side_name(-pose.rotation[axis]), side_name(pose.rotation[axis])
        at_low = (new_low[axis] - old_low[axis]).item()
        at_high = (old_high[axis] - new_high[axis]).item()
        level = [s for gap, s in ((at_low, low_side), (at_high, high_side)) if abs(gap) < 0.5]
        if level:
            words.append(f"level with the {' and '.join(level)}")
            continue
        from_low = low_side == "bottom" or abs(at_low) <= abs(at_high)
        gap, side = (at_low, low_side) if from_low else (at_high, high_side)
        words.append(f"{mm(gap)} from the {side}" if gap > 0 else f"{mm(-gap)} past the {side}")
        start, end = vector(0, 0, top), vector(0, 0, top)
        start[axis] = (old_low if from_low else old_high)[axis]
        end[axis] = (new_low if from_low else new_high)[axis]
        other = 1 - axis
        start[other] = end[other] = min(old_low[other], new_low[other]).item() if other == 1 else old_low[0]
        away = vector(0, -1, 0) if axis == 0 else vector(-1, 0, 0)
        notes.append(Measure(start, end, away, mm(abs(gap))))
    # Say measurements first, then what is level.
    words.sort(key=lambda w: w.startswith("level"))
    return words, notes


def _describe_sloping(new: Tensor, fixed: Tensor, pose: Pose) -> tuple[str, list[Note]]:
    """Where a sloping part goes, measured across the piece at each of its ends."""
    top = new[:, 2].max().item()
    upper = new[4:] if new[4:, 2].mean() > new[:4, 2].mean() else new[:4]
    ends = (upper[[0, 3]], upper[[1, 2]])
    if ends[0][:, 0].mean() > ends[1][:, 0].mean():
        ends = ends[::-1]
    choices = []
    for sign, datum in ((1, fixed[:, 1].min().item()), (-1, fixed[:, 1].max().item())):
        corners = [end[(end[:, 1] * sign).argmax()] for end in ends]
        choices.append((max(abs(c[1].item() - datum) for c in corners), datum, corners, -sign))
    _, datum, corners, way = max(choices, key=lambda c: c[0])
    across = side_name(pose.rotation[1] * way)
    notes, texts = [], []
    for corner, sign in zip(corners, (-1, 1)):
        start, end = corner.clone(), corner.clone()
        start[1], start[2], end[2] = datum, top, top
        size = abs(corner[1].item() - datum)
        notes.append(Measure(start, end, vector(sign, 0, 0), mm(size), gap=24))
        texts.append(f"{mm(size)} at the {side_name(pose.rotation[0] * sign)}")
    level = all(
        abs(a - b) < 0.5
        for a, b in (
            (new[:, 0].min().item(), fixed[:, 0].min().item()),
            (new[:, 0].max().item(), fixed[:, 0].max().item()),
        )
    )
    words = f"From the {across} edge to its outer corner, measure {' and '.join(texts)}."
    return ("Keep both ends level. " if level else "") + words, notes


GUIDES: dict[type, type[Guide]] = {CutStep: CutGuide, JoinStep: JoinGuide}


def make_cards(project: Project) -> list[tuple[str, Card]]:
    """Every step as a card, in build order, with the section it belongs to."""
    shop = Workshop(project)
    missing = missing_tools(project)
    if missing:
        raise ValueError(" ".join(str(one) for one in missing).rstrip("."))
    cards = []
    for section, step in project.build_order():
        cards.append((section, GUIDES[type(step)](shop, step).card()))
        if isinstance(step, JoinStep):
            shop.finish(step)
    return cards
