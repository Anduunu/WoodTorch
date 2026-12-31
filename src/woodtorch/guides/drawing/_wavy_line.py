from __future__ import annotations

from torch import Tensor

from woodtorch.mesh import vector


def _wavy_line(area: Tensor) -> list[Tensor]:
    """A zigzag that stays inside an area."""
    middle = area.mean(0)
    inner = middle + (area - middle) * 0.72
    size = inner.amax(0) - inner.amin(0)
    along = 0 if size[0] >= size[1] else 1
    low, high = inner[:, along].min().item(), inner[:, along].max().item()
    turns = max(5, min(15, int((high - low) / 9)))
    points = []
    for i in range(turns):
        at = low + (high - low) * (0.02 + 0.96 * i / (turns - 1))
        crossings = []
        for p, q in zip(inner, inner.roll(-1, 0)):
            if (p[along] <= at) != (q[along] <= at):
                t = (at - p[along]) / (q[along] - p[along])
                crossings.append((p + t * (q - p))[1 - along].item())
        across = min(crossings) if i % 2 else max(crossings)
        flat = (at, across) if along == 0 else (across, at)
        points.append(vector(*flat, middle[2].item()))
    return points
