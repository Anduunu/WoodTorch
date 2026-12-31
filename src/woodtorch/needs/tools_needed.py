from __future__ import annotations

from woodtorch.needs.number import number
from woodtorch.needs.uses_square import uses_square
from woodtorch.project import Project


def tools_needed(project: Project) -> set[str]:
    """The jobs in this project, named after the fields of ``Toolbox``, and "saw"."""
    toolbox, needed = project.toolbox, set()
    for cut in project.cuts:
        needed |= {"saw", "bench", "tape", "pencil", "square" if uses_square(cut, toolbox) else "ruler"}
        width = number(cut.board.width)
        bench = toolbox.bench_for_sawing(width)
        if bench is not None and not bench.grips(width):
            needed.add("clamp")
    for join in project.joins:
        for connection in join.connections:
            # Wet glue is slippery, so everything glued is clamped.
            needed |= {"glue", "clamp"} if connection.glued else set()
            needed |= {"tape", "pencil", "drill", "screwdriver"} if connection.screws else set()
    return needed
