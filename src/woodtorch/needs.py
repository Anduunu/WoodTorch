"""Which tools a project needs, and which of those someone doesn't have.

The guides decide how each step is done. The rules here say what that takes without
drawing anything, so they are quick enough to check after every change to a design.
``tests/test_needs.py`` checks that the two agree.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace

from torch import Tensor

from woodtorch.board import cot_degrees
from woodtorch.project import CutStep, Project
from woodtorch.tools import CLAMPS, Toolbox

WIDEST_SQUARE_LINE = 220.0  # A try square's blade doesn't reach across anything wider.


@dataclass(frozen=True)
class Missing:
    """A job that nothing in the toolbox can do. ``tools`` names those that could."""

    job: str
    tools: tuple[str, ...]
    why: str
    instead: str
    more: bool = False  # Whether they have one, but need another.

    def __str__(self) -> str:
        some = "another" if self.more else "some" if self.job == "glue" else "an" if self.tools[0].startswith("F-") else "a"
        names = " or ".join(filter(None, (", ".join(self.tools[:-1]), self.tools[-1])))
        return f"This needs {some} {names}, {self.why}. {self.instead}"


@dataclass(frozen=True)
class Supplies:
    """What someone already has, so that they needn't buy it.

    ``boards`` holds names from the project's ``stock``. ``screws`` says how many they have
    of each diameter and length, such as ``{(4, 40): 25}``.
    """

    boards: Collection[str] = ()
    screws: Mapping[tuple[float, float], int] = field(default_factory=dict)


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


def number(value: Tensor | float) -> float:
    if isinstance(value, Tensor):
        if value.numel() != 1:
            raise ValueError("Instructions need one design, not a batch. Choose one first")
        return value.item()
    return float(value)


def uses_square(step: CutStep, toolbox: Toolbox) -> bool:
    """Whether to draw a cut's line with a try square. A ruler can draw any line."""
    width = number(step.board.width)
    slope = width * number(cot_degrees(step.piece.end_angle))
    suits = abs(slope) < 0.5 and width <= WIDEST_SQUARE_LINE
    return suits and (toolbox.square is not None or toolbox.ruler is None)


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


def screws_needed(project: Project) -> Counter[tuple[float, float]]:
    """How many screws of each diameter and length."""
    return Counter(
        (number(screw.params[4]), number(screw.params[3]))
        for step in project.joins for connection in step.connections for screw in connection.screws
    )


def missing_tools(project: Project, owned: Collection[str] | None = None) -> list[Missing]:
    """What the project needs that its toolbox doesn't have.

    ``owned`` names the jobs that there are tools for. By default it comes from the
    project's toolbox, and any saw used for a cut counts as owned.
    """
    if owned is None:
        owned = {"saw", *(job for job, tool in vars(project.toolbox).items() if tool is not None)}
        owned |= {"bench"} if project.toolbox.benches else set()
        owned |= {"clamp"} if project.toolbox.clamps else set()
    lacking = tools_needed(project) - set(owned)
    if "ruler" in lacking:
        lacking.discard("square")  # A ruler would do both.
    found = {job: missing for job, missing in _MISSING.items() if job in lacking}
    # Some joints are too thick for some clamps. The project has already found the smallest that will do.
    used = [clamp for join in project.joins for clamp in join.clamps]
    to_get = [CLAMPS.index(clamp) for clamp in used if clamp in CLAMPS and clamp not in project.toolbox.clamps]
    too_few = next((clamp for join in project.joins for clamp in join.clamps if join.clamps.count(clamp) > clamp.count), None)
    if too_few is not None and not to_get and "clamp" not in found:
        found["clamp"] = replace(
            _MISSING["clamp"], tools=tuple(clamp.name for clamp in CLAMPS if clamp.opens >= min(too_few.opens, CLAMPS[-1].opens)),
            why="because two joints have to be held at once until the glue sets",
            instead="Otherwise, join them with screws alone.", more=True,
        )
    if to_get:
        big_enough = replace(_MISSING["clamp"], tools=tuple(clamp.name for clamp in CLAMPS[max(to_get) :]))
        if "clamp" not in found:
            big_enough = replace(
                big_enough, why="because no clamp that you have can reach around all the joints",
                instead="Otherwise, join the thickest pieces with screws alone.",
            )
        found["clamp"] = big_enough
    return [found[job] for job in _MISSING if job in found]
