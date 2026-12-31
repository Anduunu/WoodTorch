"""The space a project has to fit into, and whether anything passes through anything else.

A ``Room`` is one corner of a room: a floor, a back wall and a right wall, both thick
enough to have a ``Space``, such as an alcove, cut into them. Its origin is on the floor
at the front left, so the corner itself is at ``(width, depth, 0)``.
"""

from woodtorch.world.clash import Clash
from woodtorch.world.clashes import clashes
from woodtorch.world.room.room import Room
from woodtorch.world.room.space import WALLS, Space
from woodtorch.world.shapes.box import Box
from woodtorch.world.shapes.cylinder import Cylinder
from woodtorch.world.shapes.slope import Slope
from woodtorch.world.solids.board_solid import board_solid
from woodtorch.world.solids.overlap import overlap
from woodtorch.world.solids.solid import Solid
from woodtorch.world.stand import stand

__all__ = [
    "WALLS",
    "Box",
    "Clash",
    "Cylinder",
    "Room",
    "Slope",
    "Solid",
    "Space",
    "board_solid",
    "clashes",
    "overlap",
    "stand",
]
