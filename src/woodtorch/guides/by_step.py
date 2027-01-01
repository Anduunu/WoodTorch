from __future__ import annotations

from woodtorch.guides.cut_guide import CutGuide
from woodtorch.guides.guide import Guide
from woodtorch.guides.join_guide import JoinGuide
from woodtorch.guides.task_guide import TaskGuide
from woodtorch.project import CutStep, JoinStep, Task

GUIDES: dict[type, type[Guide]] = {CutStep: CutGuide, JoinStep: JoinGuide, Task: TaskGuide}
