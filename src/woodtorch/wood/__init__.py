"""Species of wood."""

from woodtorch.wood.as_wood import as_wood
from woodtorch.wood.pine import Pine
from woodtorch.wood.species import SPECIES
from woodtorch.wood.white_oak import WhiteOak
from woodtorch.wood.wood import Wood

__all__ = [
    "SPECIES",
    "Pine",
    "WhiteOak",
    "Wood",
    "as_wood",
]
