"""Design woodworking projects by applying realistic tools to boards."""

from woodtorch.board import Board
from woodtorch.connections import Advice, Glue, Joint, Screw, Suitability
from woodtorch.instructions import instructions_html, save_instructions
from woodtorch.operation import Operation
from woodtorch.placement import Face, PlacedBoard, contacts, rotation, touching
from woodtorch.project import Project
from woodtorch.tools import TenonSaw
from woodtorch.wood import Pine, WhiteOak, Wood

__all__ = [
    "Advice",
    "Board",
    "Face",
    "Glue",
    "Joint",
    "Operation",
    "Pine",
    "PlacedBoard",
    "Project",
    "Screw",
    "Suitability",
    "TenonSaw",
    "WhiteOak",
    "Wood",
    "contacts",
    "instructions_html",
    "rotation",
    "save_instructions",
    "touching",
]
