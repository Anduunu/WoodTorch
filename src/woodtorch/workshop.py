"""Works out where things go in a workshop: benches on the floor, hand tools on the walls, small
things on a worktop, and wood leaning against a wall. Everything is at its real size.

This is for drawing only, so it uses ordinary numbers. Each thing is described at rest, with
the middle of its bottom at the origin. For things that go against a wall, that is the middle
of its back, and it comes forward along -y.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from woodtorch.board import Board
from woodtorch.guides import IDENTITY, axes, tool_item, wood
from woodtorch.mesh import Mesh, block, join, lathe, vector
from woodtorch.placement import PlacedBoard, rotation
from woodtorch.render import WHITE, Camera, Item, paint
from woodtorch.tools import GlueBottle, Tool, Workbench
from woodtorch.world import Room, Solid, Space

SHELF = "shelf"  # Put up only when small things have no worktop to stand on.
MOST_DRAWN = 24  # Boards in one bundle. More would look the same.

_STEEL, _CARD, _BRASS = (0.45, 0.45, 0.47), (0.95, 0.93, 0.88), (0.86, 0.70, 0.30)
_PLASTER = (0.95, 0.94, 0.92)
_GAP = 70.0  # Between neighbours.
_ROOM_TO_WORK = 150.0  # Kept clear above benches and in front of spaces such as windows.
_LEAN = 3.0  # Degrees. Enough for wood to stay against the wall.
_HIGHEST, _LOWEST, _ROW = 1850.0, 300.0, 130.0  # Where the tops of hanging tools go, in rows.
_SHELF_SIZE = (1200.0, 160.0, 18.0)
_SHELF_UP = 1000.0

Box = tuple[tuple[float, float, float], tuple[float, float, float]]


@dataclass(frozen=True)
class Thing:
    """Something kept in a workshop.

    ``kept`` is "floor", "top" (of a worktop), "wall", or "lean" for wood standing against a
    wall. ``size`` is its width, depth and height. ``top`` is the length and width of its
    worktop, if small things can stand on it.
    """

    kept: str
    size: tuple[float, float, float]
    top: tuple[float, float] | None = None


@dataclass(frozen=True)
class Spot:
    """Where a thing is in the room, turned about z by ``turn`` degrees.

    ``place`` is the same as plain data, which can be saved and given to ``arrange``.
    """

    x: float
    y: float
    z: float
    turn: float
    place: Mapping


# What things look like at rest.


def _rest(mesh: Mesh, against_wall: bool) -> Mesh:
    low, high = mesh.bounds
    y = high[1] if against_wall else (low[1] + high[1]) / 2
    return mesh.moved(-torch.stack(((low[0] + high[0]) / 2, y, low[2])))


def _hanging(tool: Tool) -> Mesh:
    """A tool on its peg. Flat ones, such as a ruler, hang lengthways against the wall."""
    mesh = tool_item(tool, vector(0, 0, 0)).mesh
    low, high = mesh.bounds
    long, wide, thick = (high - low).tolist()
    if thick < min(long, wide):
        down, back = vector(0, 0, -1), vector(0, 1, 0)
        if long > wide:
            turn = axes(down, torch.linalg.cross(back, down), back)
        else:
            turn = axes(torch.linalg.cross(down, back), down, back)
        mesh = tool_item(tool, vector(0, 0, 0), turn).mesh
    mesh = _rest(mesh, True).moved(vector(0, -4, 0))
    points = mesh.points
    top = points[:, 2].max().item()
    highest = points[points[:, 2] > top - 3][:, 0]
    middle = ((highest.min() + highest.max()) / 2).item()
    peg = lathe([(5, 0), (5, 34)], _STEEL, 12).moved(vector(middle, 0, top + 5), rotation("x", 90).double())
    return join([mesh, peg])


def tool_at_rest(tool: Tool) -> Mesh:
    """A tool as it is kept, wherever its ``kept`` says that is."""
    if tool.kept == "wall":
        return _hanging(tool)
    # Glue is modelled as it is used, with its nozzle down.
    turn = rotation("x", 180).double() if isinstance(tool, GlueBottle) else IDENTITY
    return _rest(tool_item(tool, vector(0, 0, 0), turn).mesh, False)


def tool_thing(tool: Tool) -> Thing:
    low, high = tool_at_rest(tool).bounds
    top = (tool.top_length, tool.top_width) if isinstance(tool, Workbench) else None
    return Thing(tool.kept, tuple((high - low).tolist()), top)


def wood_at_rest(board: Board, count: int, room_height: float) -> list[Tensor]:
    """The corners of some boards, ordered as in ``PlacedBoard.corners``. They lean against
    a wall if they fit under the ceiling, and otherwise lie along the bottom of it."""
    length, width, thickness = (v.item() for v in (board.length, board.width, board.thickness))
    count = max(1, min(count, MOST_DRAWN))
    layers = max(1, min(count, round(math.sqrt(count * width / thickness / 2.5))))
    corners = PlacedBoard(board).corners.double()
    boards = torch.stack([
        corners + vector(0, (i // layers) * (width + 2), (i % layers) * (thickness + 1)) for i in range(count)
    ])
    if length < room_height - 20:
        # Its length goes up, its width along the wall and its thickness out from it.
        boards = boards @ axes(vector(0, 0, 1), vector(1, 0, 0), vector(0, 1, 0)).mT
        boards = boards @ rotation("x", -_LEAN).double().mT
    points = boards.reshape(-1, 3)
    low, high = points.amin(0), points.amax(0)
    boards = boards - torch.stack(((low[0] + high[0]) / 2, high[1], low[2]))
    return list(boards)


def wood_thing(board: Board, count: int, room_height: float) -> Thing:
    points = torch.cat(wood_at_rest(board, count, room_height))
    return Thing("lean", tuple((points.amax(0) - points.amin(0)).tolist()))


def screws_at_rest(length: float, diameter: float, count: int) -> Mesh:
    """An open box of screws. It is empty if there are none."""
    width, depth, height, side = max(90.0, length + 30), 74.0, 46.0, 3.0
    x, y = width / 2, depth / 2
    parts = [
        block((-x, -y, 0), (x, y, side), _CARD),
        block((-x, -y, side), (x, -y + side, height), _CARD), block((-x, y - side, side), (x, y, height), _CARD),
        block((-x, -y + side, side), (-x + side, y - side, height), _CARD),
        block((x - side, -y + side, side), (x, y - side, height), _CARD),
    ]
    r = diameter / 2
    screw = lathe([(0.1, 0), (r, diameter), (r, length - diameter), (2 * r, length)], _BRASS, 8)
    for i in range(min(count, 7)):
        turn = rotation("z", (-9, 7, -4, 10, -8, 3, 6)[i]).double() @ rotation("y", 90 if i % 2 else -90).double()
        middle = turn @ vector(0, 0, length / 2)
        at = vector((i % 3 - 1) * 4, (i - 3) * (depth - 26) / 6, height - 3 * r + (i % 2) * r)
        parts.append(screw.moved(at - middle, turn))
    return join(parts)


def screws_thing(length: float) -> Thing:
    return Thing("top", (max(90.0, length + 30), 74.0, 46.0))


def shelf_size(room: Room) -> tuple[float, float, float]:
    return (min(_SHELF_SIZE[0], room.width.item() - 100), *_SHELF_SIZE[1:])


def shelf_at_rest(size: Sequence[float]) -> Tensor:
    """The corners of the shelf that ``arrange`` puts up."""
    return PlacedBoard(Board(*size, "pine"), (-size[0] / 2, -size[1], 0)).corners.double()


# Where they go.


def _across(size: Sequence[float], turn: float) -> tuple[float, float]:
    """How far something reaches along x and y, once it is turned."""
    angle = math.radians(turn)
    c, s = abs(math.cos(angle)), abs(math.sin(angle))
    return size[0] * c + size[1] * s, size[0] * s + size[1] * c


def _within(value: float, half: float, low: float, high: float) -> float:
    """Keep something between two ends, or in the middle if it is too big."""
    if high - low < 2 * half:
        return (low + high) / 2
    return min(max(value, low + half), high - half)


def _box(thing: Thing, spot: Spot) -> Box:
    x, y = _across(thing.size, spot.turn)
    if thing.kept in ("wall", "lean"):
        if spot.place["on"] == "right":
            return (spot.x - x, spot.y - y / 2, spot.z), (spot.x, spot.y + y / 2, spot.z + thing.size[2])
        return (spot.x - x / 2, spot.y - y, spot.z), (spot.x + x / 2, spot.y, spot.z + thing.size[2])
    return (spot.x - x / 2, spot.y - y / 2, spot.z), (spot.x + x / 2, spot.y + y / 2, spot.z + thing.size[2])


def _touches(a: Box, b: Box, gap: float = 0.0) -> bool:
    return all(a[0][i] < b[1][i] + gap - 0.01 and b[0][i] < a[1][i] + gap - 0.01 for i in range(3))


class _Workshop:
    """A workshop as it is filled, one thing at a time."""

    def __init__(self, room: Room, shapes: Iterable[Solid]) -> None:
        self.width, self.depth, self.height = (v.item() for v in (room.width, room.depth, room.height))
        self.spots: dict[Hashable, Spot] = {}
        self.things: dict[Hashable, Thing] = {}
        self.taken: list[Box] = [self._in_front(space) for space in room.spaces]
        for solid in shapes:
            points = solid.corners.reshape(-1, 3)
            self.taken.append((tuple(points.amin(0).tolist()), tuple(points.amax(0).tolist())))

    def _in_front(self, space: Space) -> Box:
        """Don't hang things over a window or an alcove."""
        near, wide, up, tall = (v.item() for v in (space.from_corner, space.width, space.up, space.height))
        if space.wall == "back":
            end = self.width - near
            return (end - wide, self.depth - _ROOM_TO_WORK, up), (end, self.depth, up + tall)
        end = self.depth - near
        return (self.width - _ROOM_TO_WORK, end - wide, up), (self.width, end, up + tall)

    def put(self, key: Hashable, thing: Thing, spot: Spot) -> None:
        self.spots[key], self.things[key] = spot, thing
        low, high = _box(thing, spot)
        # Leave room to use a bench. Things on its top are kept apart separately.
        self.taken.append((low, (high[0], high[1], high[2] + (_ROOM_TO_WORK if thing.top else 0))))

    @property
    def tops(self) -> list[Hashable]:
        """The worktops, largest first."""
        found = [key for key, thing in self.things.items() if thing.top]
        return sorted(found, key=lambda key: -math.prod(self.things[key].top))

    def spot(self, thing: Thing, place: Mapping) -> Spot | None:
        """Where a saved place is, moved as little as it takes to fit. ``None`` if it is gone."""
        wide, deep, tall = thing.size
        on = place["on"]
        if thing.kept in ("wall", "lean") and on in ("back", "right"):
            long = self.width if on == "back" else self.depth
            near = _within(place["from_corner"], wide / 2, 0, long)
            up = 0.0 if thing.kept == "lean" else _within(place["up"] + tall / 2, tall / 2, 0, self.height) - tall / 2
            place = {"on": on, "from_corner": near, "up": up}
            if on == "back":
                return Spot(self.width - near, self.depth, up, 0.0, place)
            return Spot(self.width, self.depth - near, up, -90.0, place)
        if thing.kept == "floor" and on == "floor":
            x, y = _across(thing.size, place["turn"])
            x, y = _within(place["x"], x / 2, 0, self.width), _within(place["y"], y / 2, 0, self.depth)
            return Spot(x, y, 0.0, place["turn"], {**place, "x": x, "y": y})
        if thing.kept == "top" and on == "top" and place["bench"] in self.tops:
            bench, under = self.things[place["bench"]], self.spots[place["bench"]]
            x, y = _across(thing.size, place["turn"])
            x = _within(place["x"], x / 2, -bench.top[0] / 2, bench.top[0] / 2)
            y = _within(place["y"], y / 2, -bench.top[1] / 2, bench.top[1] / 2)
            angle = math.radians(under.turn)
            c, s = math.cos(angle), math.sin(angle)
            # A shelf's own middle is on the wall, not in the middle of its top.
            out = y - (bench.size[1] / 2 if bench.kept == "wall" else 0.0)
            return Spot(
                under.x + x * c - out * s, under.y + x * s + out * c, under.z + bench.size[2], under.turn + place["turn"],
                {**place, "x": x, "y": y},
            )
        return None

    def _along(self, thing: Thing, on: str, up: float, *, from_corner: bool) -> Iterator[Mapping]:
        """Free places along a wall, starting from the corner or from the far end."""
        long = self.width if on == "back" else self.depth
        half, near = thing.size[0] / 2, _GAP / 2 + thing.size[0] / 2
        for _ in range(len(self.taken) + 1):
            if near + half > long:
                return
            place = {"on": on, "from_corner": near if from_corner else long - near, "up": up}
            box = _box(thing, self.spot(thing, place))
            hits = [other for other in self.taken if _touches(box, other, _GAP)]
            if not hits:
                yield place
                return
            axis = 0 if on == "back" else 1
            far = [long - other[0][axis] if from_corner else other[1][axis] for other in hits]
            near = max(far) + _GAP + half

    def _choices(self, thing: Thing) -> Iterator[Mapping]:
        """Free places for something new, best first."""
        wide, deep, tall = thing.size
        if thing.kept == "wall":
            top = min(_HIGHEST, self.height - 100) if thing.top is None else _SHELF_UP + tall
            while top - tall >= _LOWEST:
                for on in ("back", "right"):
                    yield from self._along(thing, on, top - tall, from_corner=on == "right")
                top -= _ROW
        elif thing.kept == "lean":
            for on in ("right", "back"):
                yield from self._along(thing, on, 0.0, from_corner=True)
        elif thing.kept == "floor":
            for turn, x, y in self._floor(wide, deep):
                place = {"on": "floor", "x": x, "y": y, "turn": turn}
                spot = self.spot(thing, place)
                if (spot.x, spot.y) == (x, y) and not any(_touches(_box(thing, spot), other, _GAP) for other in self.taken):
                    yield place
        else:
            others = [_box(one, self.spots[key]) for key, one in self.things.items() if one.kept == "top"]
            for bench in self.tops:
                long, across = self.things[bench].top
                for j in range(int((across - deep) // 20) + 1):
                    for i in range(int((long - wide) // 20) + 1):
                        # From the back right, so that the front is left clear.
                        x, y = long / 2 - wide / 2 - 20 * i, across / 2 - deep / 2 - 20 * j
                        place = {"on": "top", "bench": bench, "x": x, "y": y, "turn": 0.0}
                        box = _box(thing, self.spot(thing, place))
                        if not any(_touches(box, other, 25) for other in others):
                            yield place

    def _floor(self, wide: float, deep: float) -> Iterator[tuple[float, float, float]]:
        x, y = 150 + wide / 2, self.depth - 40 - deep / 2
        while x + wide / 2 <= self.width:
            yield 0.0, x, y
            x += 50
        x, y = self.width - 40 - deep / 2, self.depth - 150 - wide / 2
        while y - wide / 2 >= 0:
            yield -90.0, x, y
            y -= 50
        y = self.depth - 40 - deep / 2
        while y - deep / 2 >= 0:
            x = 40 + wide / 2
            while x + wide / 2 <= self.width:
                yield 0.0, x, y
                x += 100
            y -= 100

    def add(self, key: Hashable, thing: Thing) -> None:
        """Find a place for something new. If the workshop is full, it goes in the way."""
        place = next(self._choices(thing), None)
        if place is None:
            place = {
                "wall": {"on": "back", "from_corner": self.width / 2, "up": self.height / 2},
                "lean": {"on": "right", "from_corner": self.depth / 2, "up": 0.0},
                "floor": {"on": "floor", "x": self.width / 2, "y": self.depth / 2, "turn": 0.0},
                "top": {"on": "top", "bench": next(iter(self.tops), None), "x": 0.0, "y": 0.0, "turn": 0.0},
            }[thing.kept]
        self.put(key, thing, self.spot(thing, place))


def in_the_way(key: Hashable, things: Mapping[Hashable, Thing], spots: Mapping[Hashable, Spot]) -> bool:
    """Whether something overlaps anything else in the workshop."""
    mine = _box(things[key], spots[key])
    return any(_touches(mine, _box(thing, spots[other])) for other, thing in things.items() if other != key)


def arrange(
    room: Room, things: Mapping[Hashable, Thing], places: Mapping[Hashable, Mapping] | None = None,
    shapes: Iterable[Solid] = (),
) -> dict[Hashable, Spot]:
    """Say where each thing goes.

    ``places`` says where some of them were put, as the ``place`` of an earlier ``Spot``. The rest
    go wherever there is space. If small things have no worktop, a ``SHELF`` is put up too.
    """
    places, workshop = places or {}, _Workshop(room, shapes)
    # Worktops come before the things that stand on them.
    order = {kept: i for i, kept in enumerate(("floor", "lean", "wall", "top"))}
    ordered = sorted(things.items(), key=lambda pair: order[pair[1].kept])

    def fill(group: Sequence[tuple[Hashable, Thing]]) -> None:
        waiting = []
        for key, thing in group:
            spot = workshop.spot(thing, places[key]) if key in places else None
            if spot is None:
                waiting.append((key, thing))
            else:
                workshop.put(key, thing, spot)
        for key, thing in waiting:
            workshop.add(key, thing)

    small = [pair for pair in ordered if pair[1].kept == "top"]
    on_shelf = any(places[key].get("bench") == SHELF for key, _ in small if key in places)
    if small and (on_shelf or not any(thing.top for thing in things.values())):
        size = shelf_size(room)
        ordered.insert(0, (SHELF, Thing("wall", size, size[:2])))
    fill([pair for pair in ordered if pair[1].top])
    fill([pair for pair in ordered if not pair[1].top and pair[1].kept != "top"])
    fill(small)
    return workshop.spots


def workshop_picture(tools: Sequence[Tool], room: Room | None = None, width: int = 1300, height: int = 860) -> bytes:
    """A PNG of a workshop with these tools in it."""
    room = room or Room(2600, 1800, 2500, 200)
    things = {index: tool_thing(tool) for index, tool in enumerate(tools)}
    items = []
    for key, spot in arrange(room, things).items():
        at, turn = vector(spot.x, spot.y, spot.z), rotation("z", spot.turn).double()
        if key == SHELF:
            items.append(wood(shelf_at_rest(shelf_size(room)) @ turn.mT + at))
        else:
            items.append(Item(tool_at_rest(tools[key]).moved(at, turn)))
    x, y, z, thick = (v.item() for v in (room.width, room.depth, room.height, room.wall))
    items += [
        Item(block((0, 0, -40), (x + thick, y + thick, 0), _PLASTER)),
        Item(block((0, y, 0), (x + thick, y + thick, z), _PLASTER)), Item(block((x, 0, 0), (x + thick, y, z), _PLASTER)),
    ]
    camera = Camera(torch.cat([item.mesh.points for item in items]), width, height, margin=12)
    return paint(items, camera, background=WHITE, detail=1)[0]
