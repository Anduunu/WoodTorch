from __future__ import annotations

from collections.abc import Collection

from woodtorch.jobs import Kit, lacking
from woodtorch.needs.missing import Missing
from woodtorch.project import Project

# What to call each tool, and what it is for. Any words after that say what to do instead.
_TOOLS: dict[str, tuple[str, str, str]] = {
    "saw": ("tenon saw", "to saw notches and other cuts that a guided saw can't make", ""),
    "mitre_saw": ("mitre saw", "to saw square lines", ""),
    "bench": ("folding workbench or sturdy table", "to work on", ""),
    "clamp": ("F-clamp", "to hold the wood still while you saw it, or while glue sets", ""),
    "tape": ("tape measure", "to measure the wood", ""),
    "pencil": ("pencil", "to mark the wood", ""),
    "square": ("try square", "to draw square lines", ""),
    "ruler": ("ruler", "to draw straight lines", ""),
    "drill": ("drill", "to make holes for screws and pegs", ""),
    "bits": ("drill bits", "to make holes of the right size, and room for the screws' heads", ""),
    "driver": ("drill-driver", "to put in the screws", ""),
    "screwdriver": ("screwdriver", "to put in the screws", ""),
    "glue": ("wood glue", "to glue the joints", "It must be for outdoor use if the piece will stand outside."),
    "hammer": ("hammer", "to tap pegs in", ""),
    "chisel": ("chisel", "to clean out notches", ""),
}

_DRIVING = ("driver", "screwdriver")  # Either puts screws in.
_BOTH = "drill-driver", "to make holes for screws and pegs, and to put in the screws", "A plain drill and a screwdriver would do as well."


def _missing_for_tasks(project: Project, owned: Collection[str] | None) -> list[Missing]:
    """Each tool that no job can be done without, and the steps that need it."""
    kit = Kit(project.toolbox, project.saw, owned)
    groups: dict[tuple[str, ...], list[str]] = {}  # Any one tool of a group will do. The titles are of the steps that need it.
    for task in project.tasks:
        for job, technique in zip(task.every_job, task.techniques(kit)):
            for group in lacking(job, kit) if technique is None else ():
                groups.setdefault(tuple(sorted(group, key=list(_TOOLS).index)), []).append(task.title)
    for group in [group for group in groups if len(group) > 1]:
        # Something else may need one of these anyway, and it does this too.
        sure = next(((tool,) for tool in group if (tool,) in groups), None)
        if sure is not None:
            groups[sure] += groups.pop(group)
    if ("drill",) in groups and _DRIVING in groups:
        groups["drill", "driver"] = groups.pop(("drill",)) + groups.pop(_DRIVING)
    order = [task.title for task in project.tasks]
    found = []
    for group, titles in groups.items():
        both = group == ("drill", "driver")  # One tool that does both is simplest.
        name, why, instead = _BOTH if both else _TOOLS[group[0]]
        found.append(Missing(
            "screwdriver" if group == _DRIVING else group[0], (name,) if both else tuple(_TOOLS[tool][0] for tool in group), why, instead,
            more=group[0] in kit and group != _DRIVING, steps=tuple(sorted(set(titles), key=order.index)),
        ))
    return found
