from __future__ import annotations

from woodtorch_studio.scene.quad import Point, Quad


def triangles(quads: list[Quad]) -> tuple[list[list[Point]], list[str]]:
    """Split faces into triangles, each with the space it belongs to."""
    shapes, owners = [], []
    for corners, owner in quads:
        for i in range(1, len(corners) - 1):
            shapes.append([corners[0], corners[i], corners[i + 1]])
            owners.append(owner)
    return shapes, owners
