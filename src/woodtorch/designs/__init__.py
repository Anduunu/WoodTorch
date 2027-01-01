"""Whole designs that are worked out from a few sizes.

Use one when its parts depend on each other in ways that a plan's formulas can't say. A plan then only has to
name it: see ``build_project``. WoodTorch has none of its own: ``find_designs`` finds those in other packages.
"""

from woodtorch.designs.choices.choice import Choice
from woodtorch.designs.choices.count_choice import CountChoice
from woodtorch.designs.choices.size_choice import SizeChoice
from woodtorch.designs.choices.wood_choice import WoodChoice
from woodtorch.designs.design import Design
from woodtorch.designs.find_designs import find_designs
from woodtorch.designs.resize import resize
from woodtorch.designs.worked_out import WorkedOut

__all__ = ["Choice", "CountChoice", "Design", "SizeChoice", "WoodChoice", "WorkedOut", "find_designs", "resize"]
