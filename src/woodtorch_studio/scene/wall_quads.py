from __future__ import annotations

from woodtorch.world import Room
from woodtorch_studio.scene.quad import Point, Quad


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
