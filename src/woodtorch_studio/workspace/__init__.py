"""One person's room, design and workshop, and everything that can be done to them.

All changes go through ``Workspace.do``, whether they come from the page or from an AI.
Nothing here is shared between workspaces, so a web app could give one to each person.
"""

from woodtorch_studio.workspace.action import Action
from woodtorch_studio.workspace.check import check
from woodtorch_studio.workspace.clash_tolerance import CLASH_TOLERANCE
from woodtorch_studio.workspace.schemas import LARGEST, MOST_OWNED
from woodtorch_studio.workspace.workspace import CHOOSING_TIME, MOST_IDEAS, MOST_THINGS, PICTURE, Workspace

__all__ = [
    "CHOOSING_TIME",
    "CLASH_TOLERANCE",
    "LARGEST",
    "MOST_IDEAS",
    "MOST_OWNED",
    "MOST_THINGS",
    "PICTURE",
    "Action",
    "Workspace",
    "check",
]
