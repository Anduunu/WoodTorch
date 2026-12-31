from __future__ import annotations

import math
from collections.abc import Mapping

from woodtorch_studio.scene.quad import Point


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
