"""The space a project has to fit into, and whether anything passes through anything else.

A ``Room`` is one corner of a room: a floor, a back wall and a right wall, both thick
enough to have a ``Space``, such as an alcove, cut into them. Its origin is on the floor
at the front left, so the corner itself is at ``(width, depth, 0)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.placement import _FACES, PlacedBoard, rotation

_SLAB = 1000.0  # How far the floor and ceiling carry on, so that nothing slips past them.
_BOX_EDGES = ((0, 1), (0, 3), (1, 2), (0, 4))


@dataclass(frozen=True, eq=False)
class Solid:
    """A solid shape with flat faces and no hollows.

    ``corners`` has shape ``(..., n, 3)``. ``faces`` lists the corners of each face,
    anticlockwise seen from outside. ``edges`` needs only one edge for each direction.
    If it is made of several ``pieces``, ``corners`` is ``(..., pieces, n, 3)``.
    """

    corners: Tensor
    faces: tuple[tuple[int, ...], ...]
    edges: tuple[tuple[int, int], ...]
    pieces: bool = False

    @property
    def normals(self) -> Tensor:
        a, b, c = (self.corners[..., [f[i] for f in self.faces], :] for i in range(3))
        return torch.nn.functional.normalize(torch.linalg.cross(b - a, c - b), dim=-1)

    @property
    def directions(self) -> Tensor:
        starts, ends = (self.corners[..., [e[i] for e in self.edges], :] for i in (0, 1))
        return torch.nn.functional.normalize(ends - starts, dim=-1)


def board_solid(part: PlacedBoard) -> Solid:
    return Solid(part.corners, tuple(_FACES.values()), _BOX_EDGES)


def _box(low: Sequence[Tensor], high: Sequence[Tensor]) -> Solid:
    (x0, y0, z0), (x1, y1, z1) = low, high
    flat = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return Solid(_points([(x, y, z) for z in (z0, z1) for x, y in flat]), tuple(_FACES.values()), _BOX_EDGES)


def _points(points: Sequence[Sequence[Tensor]]) -> Tensor:
    flat = torch.broadcast_tensors(*(value for point in points for value in point))
    return torch.stack(flat, dim=-1).unflatten(-1, (len(points), 3))


def _prism(ring: Sequence[Sequence[Tensor]], opposite: Sequence[Sequence[Tensor]]) -> Solid:
    """Join two matching ends. Both are anticlockwise, seen from the second one's side."""
    n = len(ring)
    sides = tuple((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n))
    faces = (tuple(reversed(range(n))), tuple(range(n, 2 * n)), *sides)
    edges = (*((i, (i + 1) % n) for i in range(n)), (0, n))
    return Solid(_points([*ring, *opposite]), faces, edges)


def overlap(a: Solid, b: Solid) -> Tensor:
    """How far two solids pass through each other, in mm, for each batch item.

    This is the shortest move that would separate them. Zero means that they touch, and
    less than zero that there is a gap.
    """
    # Two such solids are apart if they are apart along a face's normal, or along a
    # direction square to an edge of each.
    pairs = torch.broadcast_tensors(a.directions.unsqueeze(-2), b.directions.unsqueeze(-3))
    crossed = torch.linalg.cross(*pairs, dim=-1)
    crossed = crossed.flatten(-3, -2)
    usable = (crossed * crossed).sum(-1) > 1e-10
    # Swap in a safe direction first, so that parallel edges can't produce NaN gradients.
    crossed = torch.where(usable.unsqueeze(-1), crossed, torch.ones_like(crossed))
    crossed = torch.nn.functional.normalize(crossed, dim=-1)

    def shared(axes: Tensor) -> Tensor:
        spans_a, spans_b = a.corners @ axes.mT, b.corners @ axes.mT
        first_end = torch.minimum(spans_a.amax(-2), spans_b.amax(-2))
        return first_end - torch.maximum(spans_a.amin(-2), spans_b.amin(-2))

    between_edges = shared(crossed)
    between_edges = torch.where(usable, between_edges, torch.full_like(between_edges, torch.inf))
    everything = (shared(a.normals), shared(b.normals), between_edges)
    return torch.stack([one.amin(-1) for one in everything]).amin(0)


class _Shape:
    """Something in the room. Never modified.

    ``position`` is its left, front and bottom before it is turned. ``turn`` is in degrees
    about its own middle, anticlockwise seen from above.
    """

    def _place(self, width: Number, depth: Number, height: Number, position, turn: Number) -> None:
        if len(position) != 3:
            raise ValueError("Position must have three coordinates")
        values = as_tensors(width, depth, height, *position, turn)
        self.width, self.depth, self.height = values[:3]
        self.position, self.turn = values[3:6], values[6]
        for name in ("width", "depth", "height"):
            value = getattr(self, name)
            require((value > 0) & value.isfinite(), f"A shape's {name} must be more than zero")
        for value in values[3:]:
            require(value.isfinite(), "A shape's position must be finite")

    def _upright(self) -> Solid:
        """The shape before it is turned or moved."""
        raise NotImplementedError

    @property
    def solid(self) -> Solid:
        shape = self._upright()
        middle = _points([(self.width / 2, self.depth / 2, torch.zeros_like(self.width))])
        turned = (shape.corners - middle) @ rotation("z", self.turn).to(shape.corners).mT
        return Solid(turned + middle + _points([self.position]), shape.faces, shape.edges)


class Box(_Shape):
    """Anything box-shaped, such as a cupboard, a chimney breast or a radiator."""

    def __init__(self, width: Number, depth: Number, height: Number, position=(0.0, 0.0, 0.0), turn: Number = 0.0) -> None:
        self._place(width, depth, height, position, turn)

    def _upright(self) -> Solid:
        zero = torch.zeros_like(self.width)
        return _box((zero, zero, zero), (self.width, self.depth, self.height))


class Cylinder(_Shape):
    """An upright round shape, such as a pipe.

    It has 32 flat sides that enclose the true circle, so a clash is never missed.
    """

    SIDES = 32

    def __init__(self, diameter: Number, height: Number, position=(0.0, 0.0, 0.0), turn: Number = 0.0) -> None:
        self._place(diameter, diameter, height, position, turn)

    def _upright(self) -> Solid:
        angles = torch.arange(self.SIDES).to(self.width) * (2 * torch.pi / self.SIDES)
        radius = self.width / 2
        reach = radius / torch.cos(angles[1] / 2)
        flat = [(radius + reach * torch.cos(a), radius + reach * torch.sin(a)) for a in angles]
        zero = torch.zeros_like(self.height)
        return _prism([(x, y, zero) for x, y in flat], [(x, y, self.height) for x, y in flat])


class Slope(_Shape):
    """A wedge that rises from nothing at the front to full height at the back.

    Upside down, it is a sloping ceiling that comes down towards the back.
    """

    def __init__(
        self, width: Number, depth: Number, height: Number, position=(0.0, 0.0, 0.0),
        turn: Number = 0.0, *, upside_down: bool = False,
    ) -> None:
        self._place(width, depth, height, position, turn)
        self.upside_down = upside_down

    def _upright(self) -> Solid:
        zero, d, h = torch.zeros_like(self.width), self.depth, self.height
        outline = [(zero, h), (d, zero), (d, h)] if self.upside_down else [(zero, zero), (d, zero), (d, h)]
        return _prism([(zero, y, z) for y, z in outline], [(self.width, y, z) for y, z in outline])


WALLS = ("back", "right")


class Space:
    """A box-shaped hole in a wall, such as an alcove. As deep as the wall, it's a window.

    ``from_corner`` is the distance from the corner of the room to the nearest side, and
    ``up`` is the height of its bottom above the floor.
    """

    def __init__(
        self, wall: str, *, from_corner: Number, up: Number, width: Number, height: Number, depth: Number
    ) -> None:
        if wall not in WALLS:
            raise ValueError(f"Unknown wall {wall!r}. Choose from: {', '.join(WALLS)}")
        self.wall = wall
        self.from_corner, self.up, self.width, self.height, self.depth = as_tensors(
            from_corner, up, width, height, depth
        )


class Room:
    """The corner of a room. ``wall`` is how thick its walls are."""

    def __init__(
        self, width: Number, depth: Number, height: Number, wall: Number = 300.0,
        spaces: Sequence[Space] = (),
    ) -> None:
        self.width, self.depth, self.height, self.wall = as_tensors(width, depth, height, wall)
        self.spaces = tuple(spaces)
        for name in ("width", "depth", "height", "wall"):
            value = getattr(self, name)
            message = "The walls must be thicker than zero" if name == "wall" else f"The room's {name} must be more than zero"
            require((value > 0) & value.isfinite(), message)
        for space in self.spaces:
            long = self.width if space.wall == "back" else self.depth
            require((space.width > 0) & (space.height > 0) & (space.depth > 0),
                    "A space in a wall needs a width, height and depth of more than zero")
            require(space.depth <= self.wall,
                    "The space is deeper than the wall is thick. Make it shallower, or the wall thicker")
            require((space.from_corner >= 0) & (space.from_corner + space.width <= long),
                    f"The space doesn't fit along the {space.wall} wall. Move it or make it narrower")
            require((space.up >= 0) & (space.up + space.height <= self.height),
                    f"The space doesn't fit up the {space.wall} wall. Move it or make it shorter")

    def cells(self, wall: str) -> tuple[Tensor, Tensor, Tensor]:
        """Split a wall into a grid at the sides of its spaces.

        Returns where the grid lines are along the wall and up it, and how deep the wall
        has been cut into in each square, with shape ``(..., along, up)``. Along runs from
        the left of the back wall, or from the front of the right wall.
        """
        long, corner = (self.width + self.wall, self.width) if wall == "back" else (self.depth, self.depth)
        spaces = [space for space in self.spaces if space.wall == wall]
        zero = torch.zeros_like(long)
        sides = [(corner - s.from_corner - s.width, corner - s.from_corner) for s in spaces]
        ends = [(s.up, s.up + s.height) for s in spaces]

        def lines(pairs, last):
            values = torch.broadcast_tensors(zero, last, *(v for pair in pairs for v in pair))
            return torch.stack(values, -1).sort(-1).values

        along, up = torch.broadcast_tensors(lines(sides, long), lines(ends, self.height))
        middle_along = ((along[..., 1:] + along[..., :-1]) / 2).unsqueeze(-1)
        middle_up = ((up[..., 1:] + up[..., :-1]) / 2).unsqueeze(-2)
        cut = torch.zeros_like(middle_along * middle_up)
        for space, (left, right), (bottom, top) in zip(spaces, sides, ends):
            left, right, bottom, top, deep = (
                v[..., None, None] for v in (left, right, bottom, top, space.depth)
            )
            inside = (middle_along > left) & (middle_along < right) & (middle_up > bottom) & (middle_up < top)
            cut = torch.maximum(cut, torch.where(inside, deep, torch.zeros_like(deep)))
        return along, up, cut

    def _wall(self, wall: str) -> Solid:
        along, up, cut = self.cells(wall)
        near = self.depth if wall == "back" else self.width
        front, back = (near[..., None, None] + v for v in (cut, self.wall[..., None, None]))
        low, high = along[..., :-1, None], along[..., 1:, None]
        bottom, top = up[..., None, :-1], up[..., None, 1:]
        if wall == "back":
            solid = _box((low, front, bottom), (high, back, top))
        else:
            solid = _box((front, low, bottom), (back, high, top))
        return Solid(solid.corners.flatten(-4, -3), solid.faces, solid.edges, pieces=True)

    @property
    def solids(self) -> dict[str, Solid]:
        """Everything wood can't pass through."""

        def slab(low: Tensor, high: Tensor) -> Solid:
            start = torch.full_like(low, -10 * _SLAB)
            return _box((start, start, low), (self.width + 10 * _SLAB, self.depth + 10 * _SLAB, high))

        return {
            "floor": slab(torch.full_like(self.height, -_SLAB), torch.zeros_like(self.height)),
            "ceiling": slab(self.height, self.height + _SLAB),
            "back wall": self._wall("back"),
            "right wall": self._wall("right"),
        }


@dataclass(frozen=True, eq=False)
class Clash:
    """Two things in the same place. ``depth`` is how far one goes into the other, in mm."""

    part: str
    other: str
    depth: Tensor


def clashes(
    parts: Mapping[str, PlacedBoard],
    obstacles: Mapping[str, Solid] | None = None,
    tolerance: float = 0.05,
    *,
    among_parts: bool = True,
) -> list[Clash]:
    """Find boards that pass through each other, or through ``obstacles``.

    ``depth`` is for the worst piece of an obstacle made of several. Use
    ``among_parts=False`` to look only at the obstacles.
    """
    if not parts:
        return []
    names, found = list(parts), []
    # All boards are the same kind of solid, so compare them at once. It is much faster.
    boards = torch.stack(torch.broadcast_tensors(*(part.corners for part in parts.values())), -3)
    rows = Solid(boards.unsqueeze(-3), tuple(_FACES.values()), _BOX_EDGES)
    columns = Solid(boards.unsqueeze(-4), rows.faces, rows.edges)

    def note(depth: Tensor, part: str, other: str) -> None:
        if bool((depth > tolerance).any()):
            found.append(Clash(part, other, depth))

    between = overlap(rows, columns) if among_parts else None
    for i, name in enumerate(names if among_parts else ()):
        for j in range(i + 1, len(names)):
            note(between[..., i, j], name, names[j])
    for other, solid in (obstacles or {}).items():
        corners = solid.corners if solid.pieces else solid.corners.unsqueeze(-3)
        depth = overlap(rows, Solid(corners.unsqueeze(-4), solid.faces, solid.edges)).amax(-1)
        for i, name in enumerate(names):
            note(depth[..., i], name, other)
    return found


def stand(
    parts: Mapping[str, PlacedBoard], middle: Number, back: Number, bottom: Number, turn: Number = 0.0
) -> dict[str, PlacedBoard]:
    """Move a finished piece as a whole, without changing the piece itself.

    ``turn`` is in degrees, anticlockwise seen from above. Afterwards, its middle from
    left to right is at ``middle``, its furthest back point at ``back`` and its lowest
    point at ``bottom``.
    """
    if not parts:
        return {}
    like = next(iter(parts.values())).position
    middle, back, bottom, turn = as_tensors(middle, back, bottom, turn, like=like)
    turning = rotation("z", turn).to(like)
    corners = torch.cat([part.corners @ turning.mT for part in parts.values()], dim=-2)
    low, high = corners.amin(-2), corners.amax(-2)
    shift = torch.stack(torch.broadcast_tensors(
        middle - (low[..., 0] + high[..., 0]) / 2, back - high[..., 1], bottom - low[..., 2]
    ), -1)
    return {
        name: PlacedBoard(
            part.board, (turning @ part.position.unsqueeze(-1)).squeeze(-1) + shift, turning @ part.rotation
        )
        for name, part in parts.items()
    }
