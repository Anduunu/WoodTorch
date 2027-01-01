"""Turns the room and the design into triangles, for the page and for pictures."""

from woodtorch_studio.scene.floor_quads import FLOOR_THICKNESS, floor_quads
from woodtorch_studio.scene.idea_outline import idea_outline
from woodtorch_studio.scene.mesh_bytes import mesh_bytes
from woodtorch_studio.scene.part_solids import part_solids
from woodtorch_studio.scene.picture import picture
from woodtorch_studio.scene.quad import Point, Quad
from woodtorch_studio.scene.rough_shapes import rough_shapes
from woodtorch_studio.scene.solid_quads import solid_quads
from woodtorch_studio.scene.space_box import space_box
from woodtorch_studio.scene.triangles import triangles
from woodtorch_studio.scene.wall_quads import wall_quads

__all__ = [
    "FLOOR_THICKNESS",
    "Point",
    "Quad",
    "floor_quads",
    "idea_outline",
    "mesh_bytes",
    "part_solids",
    "picture",
    "rough_shapes",
    "solid_quads",
    "space_box",
    "triangles",
    "wall_quads",
]
