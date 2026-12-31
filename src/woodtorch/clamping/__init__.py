"""Where a clamp can hold a glued joint.

Wet glue is slippery, so every glued joint must be clamped. ``Project.join`` refuses one that
can't be, and the guides use the same rules to show where each clamp goes. The shape of each
kind of clamp is in ``tools/clamps``.

Everything here is worked out for one design at a time, with the work turned so that the
top part is pressed straight down onto the one under it.
"""

from woodtorch.clamping.all_inside import all_inside
from woodtorch.clamping.clamp_spot import ClampSpot
from woodtorch.clamping.clamps_needed import MOST_AT_ONCE, clamps_needed
from woodtorch.clamping.find_spot import find_spot
from woodtorch.clamping.lying import lying
from woodtorch.clamping.outline import outline
from woodtorch.clamping.shared_area import shared_area
from woodtorch.clamping.solid import Solid

__all__ = [
    "MOST_AT_ONCE",
    "ClampSpot",
    "Solid",
    "all_inside",
    "clamps_needed",
    "find_spot",
    "lying",
    "outline",
    "shared_area",
]
