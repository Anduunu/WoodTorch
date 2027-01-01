"""Boards and their geometry."""

from woodtorch.board.board import Board
from woodtorch.board.cot_degrees import cot_degrees
from woodtorch.board.dimension import DIMENSION
from woodtorch.board.lap import Lap
from woodtorch.board.opposite import OPPOSITE
from woodtorch.board.slot import Slot

__all__ = [
    "DIMENSION",
    "OPPOSITE",
    "Board",
    "Lap",
    "Slot",
    "cot_degrees",
]
