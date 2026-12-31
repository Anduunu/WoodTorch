from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Iterator, Mapping

from woodtorch.workshop.arranging._across import _across
from woodtorch.workshop.arranging._box import _box
from woodtorch.workshop.arranging._touches import _touches
from woodtorch.workshop.arranging._within import _within
from woodtorch.workshop.arranging.box import Box
from woodtorch.workshop.arranging.spot import Spot
from woodtorch.workshop.things.thing import Thing
from woodtorch.world import Room, Solid, Space

_GAP = 70.0  # Between neighbours.
_ROOM_TO_WORK = 150.0  # Kept clear above benches and in front of spaces such as windows.
_HIGHEST, _LOWEST, _ROW = 1850.0, 300.0, 130.0  # Where the tops of hanging tools go, in rows.
_SHELF_UP = 1000.0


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
