"""Boards and their geometry."""

from woodtorch.board.board import Board
from woodtorch.board.cot_degrees import cot_degrees
from woodtorch.board.lap import Lap
from woodtorch.board.opposite import OPPOSITE

__all__ = [
    "OPPOSITE",
    "Board",
    "Lap",
    "cot_degrees",
]
