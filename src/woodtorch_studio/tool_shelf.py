"""The tools in someone's workshop, and which of them to use for each job.

A workshop is plain data: ``tools``, a list of what they own, and ``chosen``, the name of
the one to use for each job. A job that they have no tool for isn't in ``chosen``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from woodtorch import tools as t

STARTING_KERF = 0.5

# Each job in a toolbox, what to call it, and the ordinary tools that can do it. The first is
# used first.
JOBS: dict[str, tuple[str, tuple[t.Tool, ...]]] = {
    "saw": ("Sawing", (t.TenonSaw(STARTING_KERF),)),
    "bench": ("Working on", (t.FoldingWorkbench(), t.Table())),
    "tape": ("Measuring", (t.TapeMeasure(),)),
    "pencil": ("Marking", (t.Pencil(),)),
    "square": ("Square lines", (t.TrySquare(),)),
    "ruler": ("Sloping lines", (t.Ruler(),)),
    "clamp": ("Clamping", t.CLAMPS),
    "drill": ("Drilling", (t.Drill(),)),
    "screwdriver": ("Screwing", (t.Screwdriver(),)),
    "glue": ("Gluing", (t.GlueBottle(),)),
}
KINDS = {tool.name: tool for _, tools in JOBS.values() for tool in tools}
JOB_OF = {tool.name: job for job, (_, tools) in JOBS.items() for tool in tools}
USES_ALL = ("bench", "clamp")  # Each step uses the first of these that suits it.
COUNTED = ("clamp",)  # Tools for these say how many the person ``have``, because a step can use several.
_KERF = {"kerf": "Width of the cut it makes"}
_RENAMED = {"clamp": "F-clamp"}  # Kinds that older versions called something else.

# How the page groups them when someone says what they have.
SECTIONS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Benches", "Somewhere to work. Your instructions use the first one that suits each step, or two together.", ("bench",)),
    ("Saws", "For cutting boards to length.", ("saw",)),
    ("Clamps", "They stop glued pieces from sliding, and hold wood still on a table. Say how many you "
               "have, because your instructions never use more at once. They use the first kind that fits each joint.", ("clamp",)),
    ("Measuring and marking", "Every cut and screw follows a pencil mark.", ("tape", "pencil", "square", "ruler")),
    ("Drilling and screwing", "Every screw needs a small hole first, so that the wood doesn't split.", ("drill", "screwdriver")),
    ("Gluing", "Glue is strongest between long, flat faces.", ("glue",)),
)


def size_names(kind: str) -> Mapping[str, str]:
    return _KERF if isinstance(KINDS[kind], t.TenonSaw) else KINDS[kind].sizes


def usual_sizes(kind: str) -> dict[str, float]:
    if isinstance(KINDS[kind], t.TenonSaw):
        return {"kerf": STARTING_KERF}
    return {name: getattr(KINDS[kind], name) for name in KINDS[kind].sizes}


def is_counted(kind: str) -> bool:
    return JOB_OF[kind] in COUNTED


def standard_tool(kind: str) -> dict:
    return {"name": kind, "kind": kind, "sizes": {}, "model": None, **({"have": 1} if is_counted(kind) else {})}


def new_workshop() -> dict:
    """What people start with: enough for any design, with two of the same clamp."""
    tools = [standard_tool(kind) for kind, tool in KINDS.items() if not isinstance(tool, t.QuickClamp)]
    return {
        "tools": [{**entry, "have": 2} if "have" in entry else entry for entry in tools],
        "chosen": {job: tools[0].name for job, (_, tools) in JOBS.items()},
    }


def bring_up_to_date(saved: Mapping) -> None:
    """Bring tools saved by an older version up to date."""
    names = {entry["name"] for entry in saved["tools"]}
    for old, new in _RENAMED.items():
        for entry in saved["tools"]:
            if entry["kind"] == old:
                entry["kind"] = new
                if entry["name"] == old and new not in names:
                    entry["name"] = new
                    for job, name in saved["chosen"].items():
                        if name == old:
                            saved["chosen"][job] = new
    for entry in saved["tools"]:
        if is_counted(entry["kind"]):
            entry.setdefault("have", 2)  # Instructions used to assume this.


def takes_over(entry: Mapping, current: Mapping | None) -> bool:
    """Whether a new tool is used before the one used now. A longer clamp of the same type isn't,
    because the shorter one is easier to handle."""
    if current is None or JOB_OF[entry["kind"]] != "clamp":
        return True
    new, old = (make_tool({**one, "model": None}, Path()) for one in (entry, current))
    return type(new) is not type(old) or new.opens < old.opens


def make_tool(entry: Mapping, models: Path) -> t.Tool:
    """Make a tool from its saved description. Standard tools are named after their type."""
    label = entry["name"] if entry["name"] != entry["kind"] else ""
    cad = models / f"{entry['model']}.step" if entry["model"] else None
    count = {"count": entry["have"]} if "have" in entry else {}
    return type(KINDS[entry["kind"]])(cad=cad, label=label, **count, **{**usual_sizes(entry["kind"]), **entry["sizes"]})


def make_toolbox(chosen: Mapping[str, t.Tool], others: Mapping[str, Sequence[t.Tool]]) -> t.Toolbox:
    """``others`` has the rest of the tools for the jobs in ``USES_ALL``."""
    tools = {job: chosen.get(job) for job in JOBS if job != "saw"}
    return t.Toolbox(**tools, other_benches=tuple(others["bench"]), other_clamps=tuple(others["clamp"]))
