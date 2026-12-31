from __future__ import annotations

from collections.abc import Mapping

from woodtorch_studio.scene.quad import Point


def space_box(room: Mapping, space: Mapping) -> tuple[Point, Point]:
    """The lowest and highest corners of a space in a wall, from their saved sizes."""
    back = space["wall"] == "back"
    end = room["width" if back else "depth"] - space["from_corner"]
    near = room["depth" if back else "width"]
    along, deep = (end - space["width"], end), (near, near + space["depth"])
    x, y = (along, deep) if back else (deep, along)
    return (x[0], y[0], space["up"]), (x[1], y[1], space["up"] + space["height"])
