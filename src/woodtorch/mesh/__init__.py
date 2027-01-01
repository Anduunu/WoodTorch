"""Triangle meshes for drawing. Export only: the geometry itself lives in boards."""

from woodtorch.mesh.colour import Colour
from woodtorch.mesh.join import join
from woodtorch.mesh.mesh import Mesh
from woodtorch.mesh.shapes.block import block
from woodtorch.mesh.shapes.flat_faces import flat_faces
from woodtorch.mesh.shapes.hexahedron import hexahedron
from woodtorch.mesh.shapes.lathe import lathe
from woodtorch.mesh.shapes.screw_mesh import screw_mesh
from woodtorch.mesh.shapes.strip import strip
from woodtorch.mesh.vector import vector

__all__ = [
    "Colour",
    "Mesh",
    "block",
    "flat_faces",
    "hexahedron",
    "join",
    "lathe",
    "screw_mesh",
    "strip",
    "vector",
]
