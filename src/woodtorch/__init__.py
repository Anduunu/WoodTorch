"""Design woodworking projects by applying realistic tools to boards."""

from woodtorch.board import Board
from woodtorch.operation import Operation
from woodtorch.placement import Face, PlacedBoard, contacts, rotation, touching
from woodtorch.tools import TenonSaw
from woodtorch.wood import Pine, WhiteOak, Wood

__all__ = [
    "Board",
    "Face",
    "Operation",
    "Pine",
    "PlacedBoard",
    "TenonSaw",
    "WhiteOak",
    "Wood",
    "contacts",
    "rotation",
    "touching",
]
