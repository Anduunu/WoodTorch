"""Boards positioned in 3D, and which of their faces touch."""

from woodtorch.placement.contacts import contacts
from woodtorch.placement.face import Face
from woodtorch.placement.placed_board import PlacedBoard
from woodtorch.placement.rotation import rotation
from woodtorch.placement.touching import touching

__all__ = [
    "Face",
    "PlacedBoard",
    "contacts",
    "rotation",
    "touching",
]
