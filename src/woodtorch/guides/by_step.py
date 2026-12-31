from __future__ import annotations

from woodtorch.guides.cut_guide import CutGuide
from woodtorch.guides.guide import Guide
from woodtorch.guides.join_guide import JoinGuide
from woodtorch.project import CutStep, JoinStep

GUIDES: dict[type, type[Guide]] = {CutStep: CutGuide, JoinStep: JoinGuide}
