"""Cuts that a saw can make, and what they leave.

A cut is described by where it is in the wood, never by how the wood is held.
"""

from woodtorch.cuts.cut import Cut
from woodtorch.cuts.split import split

__all__ = [
    "Cut",
    "split",
]
