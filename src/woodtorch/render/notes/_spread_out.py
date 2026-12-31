from __future__ import annotations

import math


def _spread_out(spots: dict[str, tuple[float, float]], apart: float = 25) -> None:
    """Nudge labels away from each other until none overlap."""
    names = list(spots)
    for _ in range(12):
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                (ax, ay), (bx, by) = spots[a], spots[b]
                dx, dy = (bx - ax, by - ay) if (ax, ay) != (bx, by) else (1.0, 0.0)
                gap = math.hypot(dx, dy)
                if gap < apart:
                    push = (apart - gap) / 2 / gap
                    spots[a] = ax - dx * push, ay - dy * push
                    spots[b] = bx + dx * push, by + dy * push
