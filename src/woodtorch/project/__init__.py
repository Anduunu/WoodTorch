"""Records a project as an ordered list of steps, ready to become instructions."""

from woodtorch.project.cutting_task import cutting_task
from woodtorch.project.held_together import held_together
from woodtorch.project.name_together import name_together
from woodtorch.project.point import Point
from woodtorch.project.project import Project
from woodtorch.project.steps.connection import Connection
from woodtorch.project.steps.cut_step import CutStep
from woodtorch.project.steps.join_step import JoinStep
from woodtorch.project.steps.mirror import Mirror
from woodtorch.project.steps.piece import Piece
from woodtorch.project.steps.repeat import Repeat
from woodtorch.project.steps.source import Source
from woodtorch.project.steps.supply import Supply
from woodtorch.project.steps.task import Task

__all__ = [
    "Connection",
    "CutStep",
    "JoinStep",
    "Mirror",
    "Piece",
    "Point",
    "Project",
    "Repeat",
    "Source",
    "Supply",
    "Task",
    "cutting_task",
    "held_together",
    "name_together",
]
