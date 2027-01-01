"""Cuts that a saw can make, and what they leave.

A cut is described by where it is in the wood, never by how the wood is held. Nothing here
depends on the saw. Each saw says for itself which cuts it suits.
"""

from woodtorch.cuts.cut import DIRECTIONS, Cut
from woodtorch.cuts.cut_along_grain import cut_along_grain
from woodtorch.cuts.cut_depth import cut_depth
from woodtorch.cuts.cut_lap import cut_lap
from woodtorch.cuts.practicality import Practicality
from woodtorch.cuts.split import split

__all__ = [
    "DIRECTIONS",
    "Cut",
    "Practicality",
    "cut_along_grain",
    "cut_depth",
    "cut_lap",
    "split",
]
