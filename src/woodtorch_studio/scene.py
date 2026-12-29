"""Turns the room and the design into triangles, for the page and for pictures."""

from __future__ import annotations

import math
from array import array
from collections.abc import Mapping

import torch

from woodtorch.guides import wood
from woodtorch.mesh import Mesh, vector
from woodtorch.placement import PlacedBoard
from woodtorch.render import Camera, Item, paint
from woodtorch.world import Room, Solid

FLOOR_THICKNESS = 40.0  # Only for looks.
_PAPER = (0.95, 0.94, 0.92)

Point = tuple[float, float, float]
Quad = tuple[list[Point], str]  # Its corners, and which space in the wall it belongs to.


def wall_quads(room: Room, wall: str) -> list[Quad]:
    """The surface of a wall, including the insides of its spaces."""
    along, up, cut = (values.tolist() for values in room.cells(wall))
    near = (room.depth if wall == "back" else room.width).item()
    corner = (room.width if wall == "back" else room.depth).item()
    thick = room.wall.item()
    spaces = [(i, s) for i, s in enumerate(room.spaces) if s.wall == wall]

    def point(a: float, deep: float, z: float) -> Point:
        return (a, near + deep, z) if wall == "back" else (near + deep, a, z)

    def owner(i: int, j: int) -> str:
        a, z = (along[i] + along[i + 1]) / 2, (up[j] + up[j + 1]) / 2
        found = ""
        for index, s in spaces:
            right, bottom = corner - s.from_corner.item(), s.up.item()
            inside = right - s.width.item() < a < right and bottom < z < bottom + s.height.item()
            if inside and s.depth.item() >= cut[i][j]:
                found = str(index)
        return found

    def depth(i: int, j: int) -> float:
        inside = 0 <= i < len(cut) and 0 <= j < len(cut[0])
        return cut[i][j] if inside else thick

    def side_owner(first: tuple[int, int], second: tuple[int, int]) -> str:
        cells = [c for c in (first, second) if 0 <= c[0] < len(cut) and 0 <= c[1] < len(cut[0])]
        return owner(*max(cells, key=lambda c: depth(*c))) if len(cells) == 2 else ""

    quads: list[Quad] = []
    for i, (a0, a1) in enumerate(zip(along, along[1:])):
        for j, (z0, z1) in enumerate(zip(up, up[1:])):
            if a1 - a0 < 1e-6 or z1 - z0 < 1e-6:
                continue
            d = cut[i][j]
            if d < thick:
                for deep, whose in ((d, owner(i, j)), (thick, "")):
                    quads.append(([point(a0, deep, z0), point(a1, deep, z0), point(a1, deep, z1), point(a0, deep, z1)], whose))
    # Between squares of different depths, and around the outside.
    for i in range(len(along)):
        for j, (z0, z1) in enumerate(zip(up, up[1:])):
            p, q = depth(i - 1, j), depth(i, j)
            if p != q and z1 - z0 > 1e-6:
                a = along[i]
                quads.append(([point(a, p, z0), point(a, q, z0), point(a, q, z1), point(a, p, z1)], side_owner((i - 1, j), (i, j))))
    for j in range(len(up)):
        for i, (a0, a1) in enumerate(zip(along, along[1:])):
            p, q = depth(i, j - 1), depth(i, j)
            if p != q and a1 - a0 > 1e-6:
                z = up[j]
                quads.append(([point(a0, p, z), point(a1, p, z), point(a1, q, z), point(a0, q, z)], side_owner((i, j - 1), (i, j))))
    return quads


def floor_quads(room: Room) -> list[Quad]:
    x, y = (room.width + room.wall).item(), (room.depth + room.wall).item()
    low, high = [(px, py, -FLOOR_THICKNESS) for px, py in ((0, 0), (x, 0), (x, y), (0, y))], []
    high = [(px, py, 0.0) for px, py, _ in low]
    sides = [[low[i], low[(i + 1) % 4], high[(i + 1) % 4], high[i]] for i in range(4)]
    return [(quad, "") for quad in (low, high, *sides)]


def solid_quads(solid: Solid) -> list[Quad]:
    corners = solid.corners.tolist()
    return [([tuple(corners[i]) for i in face], "") for face in solid.faces]


def idea_outline(idea: Mapping) -> dict[str, list]:
    """A rough sketch as it stands in the room: the corners of its boxes, and its lines.

    Corners go in the order x, then y, then z, with the lower one first. It is placed in the
    same way as ``woodtorch.stand`` places a design."""
    turn = math.radians(idea["stand"]["turn"])
    c, s = math.cos(turn), math.sin(turn)

    def turned(x: float, y: float, z: float) -> Point:
        return x * c - y * s, x * s + y * c, z

    boxes = [
        [turned(x + w * (i & 1), y + d * (i >> 1 & 1), z + h * (i >> 2)) for i in range(8)]
        for x, y, z, w, d, h in idea["boxes"]
    ]
    lines = [[turned(*line[:3]), turned(*line[3:])] for line in idea["lines"]]
    xs, ys, zs = zip(*(point for shape in (*boxes, *lines) for point in shape))
    shift = (
        idea["stand"]["middle"] - (min(xs) + max(xs)) / 2, idea["stand"]["back"] - max(ys),
        idea["stand"]["bottom"] - min(zs),
    )

    def place(shapes: list) -> list:
        return [[[round(v + by, 2) for v, by in zip(point, shift)] for point in shape] for shape in shapes]

    return {"boxes": place(boxes), "lines": place(lines)}


def space_box(room: Mapping, space: Mapping) -> tuple[Point, Point]:
    """The lowest and highest corners of a space in a wall, from their saved sizes."""
    back = space["wall"] == "back"
    end = room["width" if back else "depth"] - space["from_corner"]
    near = room["depth" if back else "width"]
    along, deep = (end - space["width"], end), (near, near + space["depth"])
    x, y = (along, deep) if back else (deep, along)
    return (x[0], y[0], space["up"]), (x[1], y[1], space["up"] + space["height"])


def rough_shapes(parts: Mapping[str, PlacedBoard]) -> dict[str, dict[str, list[float]]]:
    """Each part as a box or a sloping line, in the form that a rough sketch uses."""
    shapes = {}
    for name, part in parts.items():
        low, high = part.corners.amin(0), part.corners.amax(0)
        square = (part.rotation.abs() > 0.999).sum() == 3
        if square:
            shapes[name] = {"box": [round(v, 1) + 0.0 for v in (*low.tolist(), *(high - low).tolist())]}
        else:
            # The board runs along its own x, from its start to its end.
            half = part.rotation[:, 0] * part.board.length / 2
            middle = (low + high) / 2
            shapes[name] = {"line": [round(v, 1) + 0.0 for v in (*(middle - half).tolist(), *(middle + half).tolist())]}
    return shapes


def triangles(quads: list[Quad]) -> tuple[list[list[Point]], list[str]]:
    """Split faces into triangles, each with the space it belongs to."""
    shapes, owners = [], []
    for corners, owner in quads:
        for i in range(1, len(corners) - 1):
            shapes.append([corners[0], corners[i], corners[i + 1]])
            owners.append(owner)
    return shapes, owners


def _mesh(quads: list[Quad]) -> Mesh:
    shapes, owners = triangles(quads)
    faces = [i for i, (corners, _) in enumerate(quads) for _ in range(len(corners) - 2)]
    known = sorted(set(owners))
    count = len(shapes)
    return Mesh(
        torch.tensor(shapes, dtype=torch.float64), torch.tensor(faces),
        torch.tensor([known.index(o) for o in owners]), vector(*_PAPER).expand(count, 3),
    )


def mesh_bytes(mesh: Mesh) -> bytes:
    """A mesh as 11 small floats for each triangle: its corners, how light it is, and its body."""
    count = len(mesh.triangles)
    # Dark parts get a little tone, so that tools are easy to recognise. This matches render.py.
    tone = 0.78 + 0.22 * mesh.colours.mean(-1, keepdim=True)
    rows = torch.cat((mesh.triangles.reshape(count, 9), tone, mesh.bodies[:, None].double()), -1)
    return array("f", rows.flatten().tolist()).tobytes()


def picture(
    room: Room, shapes: Mapping[str, Solid], parts: Mapping[str, PlacedBoard], *, close_up: bool,
    width: int = 900, height: int = 640,
) -> bytes:
    """A PNG of everything, or with ``close_up``, framed on the design."""
    items = [Item(_mesh(floor_quads(room)))] + [Item(_mesh(wall_quads(room, w))) for w in ("back", "right")]
    items += [Item(_mesh(solid_quads(solid))) for solid in shapes.values()]
    boards = [wood(part.corners) for part in parts.values()]
    framed = boards if close_up and boards else items + boards
    camera = Camera(torch.cat([item.mesh.points for item in framed]), width, height)
    return paint(items + boards, camera, detail=1)[0]
