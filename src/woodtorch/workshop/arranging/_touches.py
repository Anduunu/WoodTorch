from __future__ import annotations

from woodtorch.workshop.arranging.box import Box


def _touches(a: Box, b: Box, gap: float = 0.0) -> bool:
    return all(a[0][i] < b[1][i] + gap - 0.01 and b[0][i] < a[1][i] + gap - 0.01 for i in range(3))
