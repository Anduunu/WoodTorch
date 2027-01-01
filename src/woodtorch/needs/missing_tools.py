from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace

from woodtorch.needs._missing_for_tasks import _missing_for_tasks
from woodtorch.needs.missing import Missing
from woodtorch.needs.tools_needed import tools_needed
from woodtorch.needs.uses_square import WIDEST_SQUARE_LINE
from woodtorch.project import Project
from woodtorch.tools import CLAMPS

_MISSING = {one.job: one for one in (
    Missing("saw", ("tenon saw",), "to cut the wood", "There is no way to make the pieces without one yet."),
    Missing(
        "bench", ("folding workbench", "sturdy table"), "to work on",
        "The wood has to be held still while you saw it.",
    ),
    Missing("tape", ("tape measure",), "to measure the wood", "Every piece has to be measured before it is cut."),
    Missing("pencil", ("pencil",), "to mark the wood", "Every cut follows a pencil line."),
    Missing(
        "square", ("try square", "ruler"), "to draw straight lines to saw along",
        "Without one, the cuts won't be straight.",
    ),
    Missing(
        "ruler", ("ruler",), "to draw lines that slope or go across wide boards",
        f"Otherwise, use a try square, with only square cuts in boards up to {WIDEST_SQUARE_LINE:.0f} mm wide.",
    ),
    Missing(
        "clamp", tuple(clamp.name for clamp in CLAMPS), "to hold the wood still while you saw it, or while glue sets",
        "Otherwise, join the pieces with screws alone, and saw on a folding workbench, using boards "
        "narrow enough for it to grip.",
    ),
    Missing(
        "drill", ("drill",), "to make pilot holes, which stop screws from splitting the wood",
        "Otherwise, join the pieces with glue alone, where long-grain faces meet.",
    ),
    Missing(
        "screwdriver", ("screwdriver",), "to put in the screws",
        "Otherwise, join the pieces with glue alone, where long-grain faces meet.",
    ),
    Missing("glue", ("wood glue",), "to glue the joints", "Otherwise, join the pieces with screws alone."),
)}


def missing_tools(project: Project, owned: Collection[str] | None = None) -> list[Missing]:
    """What the project needs that its toolbox doesn't have.

    ``owned`` names the jobs that there are tools for. By default it comes from the
    project's toolbox, and any saw used for a cut counts as owned.
    """
    if owned is None:
        owned = {"saw", *(job for job, tool in vars(project.toolbox).items() if tool is not None)}
        owned |= {"bench"} if project.toolbox.benches else set()
        owned |= {"clamp"} if project.toolbox.clamps else set()
    lacking = tools_needed(project) - set(owned) if project.cuts or project.joins else set()
    if "ruler" in lacking:
        lacking.discard("square")  # A ruler would do both.
    found = {job: missing for job, missing in _MISSING.items() if job in lacking}
    # Some joints are too thick for some clamps. The project has already found the smallest that will do.
    steps = [*project.joins, *project.cuts]
    used = [clamp for step in steps for clamp in step.clamps]
    to_get = [CLAMPS.index(clamp) for clamp in used if clamp in CLAMPS and clamp not in project.toolbox.clamps]
    short, too_few = next(((step, clamp) for step in steps for clamp in step.clamps if step.clamps.count(clamp) > clamp.count), (None, None))
    otherwise = "Otherwise, saw on a folding workbench, using boards that it can grip."
    if too_few is not None and not to_get and "clamp" not in found:
        sawing = short in project.cuts
        found["clamp"] = replace(
            _MISSING["clamp"], tools=tuple(clamp.name for clamp in CLAMPS if clamp.opens >= min(too_few.opens, CLAMPS[-1].opens)),
            why="because the wood has to be held in two places while you saw it" if sawing
            else "because two joints have to be held at once until the glue sets",
            instead=otherwise if sawing else "Otherwise, join them with screws alone.", more=True,
        )
    if to_get:
        big_enough = replace(_MISSING["clamp"], tools=tuple(clamp.name for clamp in CLAMPS[max(to_get) :]))
        if "clamp" not in found:
            joining = any(clamp in CLAMPS and clamp not in project.toolbox.clamps for join in project.joins for clamp in join.clamps)
            big_enough = replace(
                big_enough,
                why="because no clamp that you have can reach around all the joints" if joining
                else "because no clamp that you have can hold the wood while you saw it",
                instead="Otherwise, join the thickest pieces with screws alone." if joining else otherwise,
            )
        found["clamp"] = big_enough
    for one in _missing_for_tasks(project, owned):
        # A project can have both kinds of step. What its tasks say is more exact, because it names them.
        found[one.job] = one
    return [found[job] for job in dict.fromkeys((*_MISSING, *found)) if job in found]
