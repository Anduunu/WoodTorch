"""Design woodworking projects by applying realistic tools to boards."""

from woodtorch.board import Board
from woodtorch.connections import Advice, Glue, Joint, Screw, Suitability
from woodtorch.instructions import instructions_html, save_instructions
from woodtorch.operation import Operation
from woodtorch.placement import Face, PlacedBoard, contacts, rotation, touching
from woodtorch.plan import build_project, evaluate
from woodtorch.project import Project
from woodtorch.tools import FoldingWorkbench, Table, TenonSaw, Tool, Toolbox, Workbench
from woodtorch.wood import Pine, WhiteOak, Wood
from woodtorch.world import Box, Clash, Cylinder, Room, Slope, Solid, Space, clashes, overlap, stand

__all__ = [
    "Advice",
    "Board",
    "Box",
    "Clash",
    "Cylinder",
    "Face",
    "FoldingWorkbench",
    "Glue",
    "Joint",
    "Operation",
    "Pine",
    "PlacedBoard",
    "Project",
    "Room",
    "Screw",
    "Slope",
    "Solid",
    "Space",
    "Suitability",
    "Table",
    "TenonSaw",
    "Tool",
    "Toolbox",
    "WhiteOak",
    "Wood",
    "Workbench",
    "build_project",
    "clashes",
    "contacts",
    "evaluate",
    "instructions_html",
    "overlap",
    "rotation",
    "save_instructions",
    "stand",
    "touching",
]
