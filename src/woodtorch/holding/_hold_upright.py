from __future__ import annotations

from woodtorch.board import DIMENSION, Board
from woodtorch.cuts import Cut, cut_depth
from woodtorch.holding.bench_height import bench_height
from woodtorch.holding.hold import Hold
from woodtorch.holding.way import Way
from woodtorch.mesh import vector

# Both of these are our own guesses, not from a source. Check them with a woodworker. See docs/half-laps.md.
_CLEAR = 10.0  # How far the saw stays above the jaws.
_WOBBLE = 4.0  # Wood that sticks out by more than this many times its thickness shakes as it is sawn.


def _hold_upright(board: Board, cut: Cut, way: Way) -> Hold | None:
    """Stand a board in a bench's jaws for a cut into its end.

    The jaws press on the two faces that the cut is level with. This is the only hold in one
    place instead of two, because the jaws press flat on both sides of the wood, like a vise.
    """
    bench = way.bench
    if way.clamps or not bench.jaws_open:
        return None
    showing = cut_depth(board, cut) + _CLEAR
    thick, held = getattr(board, DIMENSION[cut.measured_from]), board.length - showing
    steady = (showing <= _WOBBLE * thick) & (thick <= bench.jaws_open)
    # Enough to fill the jaws, without reaching the floor.
    fits = (held >= bench.top_thickness) & (held <= bench_height(bench))
    if not bool((steady & fits).all()):
        return None
    return Hold(bench, vector(0, 0, 0), upright=showing.max().item())
