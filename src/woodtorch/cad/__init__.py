"""Reads the CAD models of tools and turns them into triangles for drawing.

STEP files are the real models. Reading them needs build123d (the ``cad`` extra),
so each packaged model also has a ready-made triangle file beside it. That file
records which STEP file it came from, and is ignored if the STEP file changes.
"""

from woodtorch.cad.load_model import load_model
from woodtorch.cad.triangles_are_current import triangles_are_current
from woodtorch.cad.triangles_path import triangles_path
from woodtorch.cad.write_triangles import write_triangles

__all__ = [
    "load_model",
    "triangles_are_current",
    "triangles_path",
    "write_triangles",
]
