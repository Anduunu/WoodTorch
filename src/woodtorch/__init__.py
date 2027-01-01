"""Design woodworking projects by applying realistic tools to boards."""

from woodtorch.board import Board
from woodtorch.connections import Advice, Glue, Joint, Screw, Suitability, combine_glue, combine_glue_and_screws
from woodtorch.cuts import Cut, Practicality
from woodtorch.instructions import instructions_html, save_instructions
from woodtorch.needs import Missing, Supplies, missing_tools
from woodtorch.operation import Operation
from woodtorch.placement import Face, PlacedBoard, contacts, rotation, touching
from woodtorch.plan import build_project, evaluate, plan_text, read_plan
from woodtorch.project import Project
from woodtorch.tools import BandSaw, Clamp, FoldingWorkbench, QuickClamp, Saw, Table, TenonSaw, Tool, Toolbox, Workbench, rank_saws
from woodtorch.wood import Pine, WhiteOak, Wood
from woodtorch.world import Box, Clash, Cylinder, Room, Slope, Solid, Space, clashes, overlap, stand

__all__ = [
    "Advice",
    "BandSaw",
    "Board",
    "Box",
    "Clamp",
    "Clash",
    "Cut",
    "Cylinder",
    "Face",
    "FoldingWorkbench",
    "Glue",
    "Joint",
    "Missing",
    "Operation",
    "Pine",
    "PlacedBoard",
    "Practicality",
    "Project",
    "QuickClamp",
    "Room",
    "Saw",
    "Screw",
    "Slope",
    "Solid",
    "Space",
    "Suitability",
    "Supplies",
    "Table",
    "TenonSaw",
    "Tool",
    "Toolbox",
    "WhiteOak",
    "Wood",
    "Workbench",
    "build_project",
    "clashes",
    "combine_glue",
    "combine_glue_and_screws",
    "contacts",
    "evaluate",
    "instructions_html",
    "missing_tools",
    "overlap",
    "plan_text",
    "rank_saws",
    "read_plan",
    "rotation",
    "save_instructions",
    "stand",
    "touching",
]
