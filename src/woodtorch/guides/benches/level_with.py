from __future__ import annotations

from collections.abc import Sequence

from woodtorch.guides.benches.bench_height import bench_height
from woodtorch.tools import Workbench

_LEVEL = 5.0  # How closely the heights of two benches must match to share the work.


def level_with(bench: Workbench, benches: Sequence[Workbench]) -> list[Workbench]:
    """The other benches that work can rest on at the same time as this one."""
    height = bench_height(bench)
    return [
        other for other in benches
        if other is not bench and abs(bench_height(other) - height) <= _LEVEL
    ]
