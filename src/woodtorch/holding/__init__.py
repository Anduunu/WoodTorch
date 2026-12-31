"""How wood is held still while it is sawn.

The wood must be held in two places, or it can turn. Both are on the same side of the line, and
clear of the saw. A folding workbench's jaws do this with two pegs, and any other bench needs two
clamps. ``Project.cut`` refuses a cut that nothing can hold the wood for.

``clamping`` finds the places that a clamp can reach, as it does for glue.
"""

from woodtorch.holding.find_hold import find_hold
from woodtorch.holding.first_hold import first_hold
from woodtorch.holding.hold import Hold
from woodtorch.holding.nowhere_to_hold import nowhere_to_hold
from woodtorch.holding.way import Way
from woodtorch.holding.ways_to_hold import ways_to_hold

__all__ = [
    "Hold",
    "Way",
    "find_hold",
    "first_hold",
    "nowhere_to_hold",
    "ways_to_hold",
]
