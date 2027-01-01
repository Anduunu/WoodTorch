"""How wood is held still while it is sawn.

The wood must be held in two places, or it can turn. Both are on the same side of the line, and
clear of the saw. A folding workbench's jaws do this with two pegs, and any other bench needs two
clamps. ``Project.cut`` refuses a cut that nothing can hold the wood for.

The exception is a cut that stops part way into an end, for a half-lap. The board then stands in a
folding workbench's jaws, which press flat on both sides of it.

``clamping`` finds the places that a clamp can reach, as it does for glue.
"""

from woodtorch.holding.bench_height import bench_height
from woodtorch.holding.find_hold import find_hold
from woodtorch.holding.first_hold import first_hold
from woodtorch.holding.hold import Hold
from woodtorch.holding.hold_steady import hold_steady
from woodtorch.holding.nowhere_to_hold import nowhere_to_hold
from woodtorch.holding.steady import Steady
from woodtorch.holding.way import Way
from woodtorch.holding.ways_to_hold import ways_to_hold

__all__ = [
    "Hold",
    "Steady",
    "Way",
    "bench_height",
    "find_hold",
    "first_hold",
    "hold_steady",
    "nowhere_to_hold",
    "ways_to_hold",
]
