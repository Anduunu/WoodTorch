from __future__ import annotations

from woodtorch.holding._bench_top import _bench_top
from woodtorch.holding._find_spots import _find_spots
from woodtorch.holding._lines import _Line
from woodtorch.holding.hold import Hold
from woodtorch.holding.way import Way
from woodtorch.mesh import vector

_GAP = 15.0  # The line is this far past the edge of the bench.


def _hold_along(line: _Line, way: Way) -> Hold | None:
    """Hold a board for a cut along it. The wider side is on the bench, and the other hangs over the edge.

    Jaws are no use, because the saw would run between them and into the bench.
    """
    if not way.clamps:
        return None
    bench = way.bench
    left, right = max(0.0, line.far_start), min(line.length, line.far_end)
    behind = line.width - line.near >= line.near
    edge = line.near + (_GAP if behind else -_GAP)
    low, high = (edge, line.width) if behind else (0.0, edge)
    if high - low < max(clamp.pad for clamp in way.clamps):
        return None
    for sideways in (False, True):
        along, across = (bench.top_width, bench.top_length) if sideways else (bench.top_length, bench.top_width)
        x = (left + right) / 2
        middle = vector(x, edge + (across if behind else -across) / 2, 0)
        held = max(left, x - along / 2), min(right, x + along / 2), low, high
        spots = _find_spots(line, held, _bench_top(bench, middle, sideways), way)
        if spots is not None:
            return Hold(bench, middle, sideways, spots=spots)
    return None
