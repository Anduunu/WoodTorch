"""Draws 3D scenes as pencil sketches, called "Andy's Pencil".

Only wood is coloured in. Tools are plain pencil drawings, shadows are hatched, and
red always means "do this now". Lines wobble slightly but never leave their edge, so
the pictures stay accurate.

Shapes are filled in with a depth buffer, so any mix of boards and CAD models hides
correctly. Text and measurements go on top as SVG, so that they stay sharp.
"""

from woodtorch.render.camera import TOWARDS_VIEWER, Camera
from woodtorch.render.colours import INK, PAPER, RED, RED_PENCIL, WHITE
from woodtorch.render.item import Item
from woodtorch.render.notes.arrow import Arrow
from woodtorch.render.notes.mark import Mark
from woodtorch.render.notes.measure import Measure
from woodtorch.render.notes.note import Note
from woodtorch.render.notes.turn import Turn
from woodtorch.render.painting.paint import paint
from woodtorch.render.scene import Scene

__all__ = [
    "INK",
    "PAPER",
    "RED",
    "RED_PENCIL",
    "TOWARDS_VIEWER",
    "WHITE",
    "Arrow",
    "Camera",
    "Item",
    "Mark",
    "Measure",
    "Note",
    "Scene",
    "Turn",
    "paint",
]
