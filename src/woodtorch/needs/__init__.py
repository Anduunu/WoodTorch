"""Which tools a project needs, and which of those someone doesn't have.

The guides decide how each step is done. The rules here say what that takes without
drawing anything, so they are quick enough to check after every change to a design.
``tests/test_needs.py`` checks that the two agree.
"""

from woodtorch.needs.missing import Missing
from woodtorch.needs.missing_tools import missing_tools
from woodtorch.needs.number import number
from woodtorch.needs.screws_needed import screws_needed
from woodtorch.needs.supplies import Supplies
from woodtorch.needs.tools_for_tasks import tools_for_tasks
from woodtorch.needs.tools_needed import tools_needed
from woodtorch.needs.uses_square import WIDEST_SQUARE_LINE, uses_square

__all__ = [
    "WIDEST_SQUARE_LINE",
    "Missing",
    "Supplies",
    "missing_tools",
    "number",
    "screws_needed",
    "tools_for_tasks",
    "tools_needed",
    "uses_square",
]
