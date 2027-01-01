"""How each type of operation is explained, one small action at a time.

Every operation follows the same pattern, so that a beginner always knows what is
coming: get the parts and tools, prepare, do the work, repeat it if needed, then
check. ``Guide`` enforces that pattern. To explain a new operation, subclass
``Guide`` and add it to ``GUIDES``; for a new way of joining, subclass ``Method``
and add it to ``METHODS``.

Pictures use bench coordinates: x to the right, y away from you, and z upwards
from the top of the bench, or from the floor.
"""

from woodtorch.guides.benches.level_with import level_with
from woodtorch.guides.benches.on_benches import on_benches
from woodtorch.guides.by_step import GUIDES
from woodtorch.guides.cards.action import Action
from woodtorch.guides.cards.card import Card
from woodtorch.guides.cards.need import Need
from woodtorch.guides.colours import BRIGHT, BRIGHT_END, GLUE, HOLE, PALE, PALE_END, TAPE
from woodtorch.guides.cut_guide import CutGuide
from woodtorch.guides.drawing.axes import axes
from woodtorch.guides.drawing.board_item import board_item
from woodtorch.guides.drawing.facing import facing
from woodtorch.guides.drawing.hold_items import hold_items
from woodtorch.guides.drawing.lean import lean
from woodtorch.guides.drawing.piece_item import piece_item
from woodtorch.guides.drawing.shortened import shortened
from woodtorch.guides.drawing.stood_up import stood_up
from woodtorch.guides.drawing.tool_item import IDENTITY, tool_item
from woodtorch.guides.drawing.wood import wood
from woodtorch.guides.guide import Guide
from woodtorch.guides.join_guide import JoinGuide
from woodtorch.guides.make_cards import make_cards
from woodtorch.guides.methods.by_kind import METHODS
from woodtorch.guides.methods.glue_method import GlueMethod
from woodtorch.guides.methods.method import Method
from woodtorch.guides.methods.screw_method import ScrewMethod
from woodtorch.guides.pose import Pose
from woodtorch.guides.setup import Setup
from woodtorch.guides.task_guide import TaskGuide
from woodtorch.guides.tool_key import tool_key
from woodtorch.guides.words.letter import letter
from woodtorch.guides.words.mm import mm
from woodtorch.guides.words.side_name import side_name
from woodtorch.guides.workshop import Workshop

__all__ = [
    "BRIGHT",
    "BRIGHT_END",
    "GLUE",
    "GUIDES",
    "HOLE",
    "IDENTITY",
    "METHODS",
    "PALE",
    "PALE_END",
    "TAPE",
    "Action",
    "Card",
    "CutGuide",
    "GlueMethod",
    "Guide",
    "JoinGuide",
    "Method",
    "Need",
    "Pose",
    "ScrewMethod",
    "Setup",
    "TaskGuide",
    "Workshop",
    "axes",
    "board_item",
    "facing",
    "hold_items",
    "lean",
    "letter",
    "level_with",
    "make_cards",
    "mm",
    "on_benches",
    "piece_item",
    "shortened",
    "side_name",
    "stood_up",
    "tool_item",
    "tool_key",
    "wood",
]
