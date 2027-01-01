from __future__ import annotations

from woodtorch.holding._bench_top import _bench_top
from woodtorch.holding._find_spots import _find_spots
from woodtorch.holding._lines import _Line
from woodtorch.holding.hold import Hold
from woodtorch.holding.way import Way
from woodtorch.mesh import vector

_GAP = 30.0  # The line is this far past the end of the bench.
_NEAR = 400.0  # Clamps go within this distance of the end of the bench, where they do the most good.


def _hold_across(line: _Line, way: Way) -> Hold | None:
    """Hold a board for a cut across it. The longer side is on the bench, and the other hangs off the end."""
    bench, half = way.bench, way.bench.top_length / 2
    left, right = max(0.0, line.far_start), min(line.length, line.far_end)
    to_the_right = line.length - line.near >= line.near
    # The end of the bench, and how much of it the wood covers.
    edge = max(line.near, line.far) + _GAP if to_the_right else min(line.near, line.far) - _GAP
    away = 1 if to_the_right else -1
    covered = min((right - edge) if to_the_right else (edge - left), bench.top_length)
    middle = edge + away * half
    if not way.clamps:
        pegs = bench.pegs(covered) if bench.grips(line.width) else None
        if pegs is None:
            return None
        return Hold(bench, vector(middle, line.width / 2, 0), pegs=tuple(edge + away * peg for peg in pegs))
    # Without jaws, line the wood up with the front edge and clamp it there.
    held = sorted((edge, edge + away * min(covered, _NEAR)))
    centre = vector(middle, bench.top_width / 2, 0)
    spots = _find_spots(line, (*held, 0.0, min(line.width, bench.top_width)), _bench_top(bench, centre, False), way) if covered > 0 else None
    return None if spots is None else Hold(bench, centre, spots=spots)
