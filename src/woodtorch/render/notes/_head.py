from __future__ import annotations

import math


def _head(x: float, y: float, dx: float, dy: float, size: float, colour: str) -> str:
    length = math.hypot(dx, dy) or 1
    dx, dy = dx / length * size, dy / length * size
    points = f"{x:.1f},{y:.1f} {x - dx - dy / 2:.1f},{y - dy + dx / 2:.1f} {x - dx + dy / 2:.1f},{y - dy - dx / 2:.1f}"
    return f'<polygon points="{points}" fill="{colour}"/>'
