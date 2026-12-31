from __future__ import annotations

from dataclasses import dataclass

from woodtorch.render import Scene
from woodtorch.tools import Tool


@dataclass(frozen=True, eq=False)
class Action:
    """One small thing to do, with one picture."""

    name: str
    caption: str
    scene: Scene
    tools: tuple[Tool, ...] = ()
