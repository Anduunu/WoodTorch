from __future__ import annotations

from collections import Counter

from woodtorch.needs.number import number
from woodtorch.project import Project


def screws_needed(project: Project) -> Counter[tuple[float, float]]:
    """How many screws of each diameter and length."""
    found = Counter(
        (number(screw.params[4]), number(screw.params[3]))
        for step in project.joins for connection in step.connections for screw in connection.screws
    )
    for task in project.tasks:
        for diameter, length, count in task.screws:
            found[diameter, length] += count
    return found
