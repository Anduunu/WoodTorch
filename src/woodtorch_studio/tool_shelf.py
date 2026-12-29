"""The tools that someone owns, and which of them to use for each job."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from woodtorch import tools as t

# Each job in a toolbox, what to call it, and the types of tool that can do it. The first
# type is what people start with.
JOBS: dict[str, tuple[str, tuple[type[t.Tool], ...]]] = {
    "saw": ("Sawing", (t.TenonSaw,)),
    "bench": ("Working on", (t.FoldingWorkbench, t.Table)),
    "tape": ("Measuring", (t.TapeMeasure,)),
    "pencil": ("Marking", (t.Pencil,)),
    "square": ("Square lines", (t.TrySquare,)),
    "ruler": ("Sloping lines", (t.Ruler,)),
    "clamp": ("Clamping", (t.Clamp,)),
    "drill": ("Drilling", (t.Drill,)),
    "screwdriver": ("Screwing", (t.Screwdriver,)),
    "glue": ("Gluing", (t.GlueBottle,)),
}
KINDS = {kind.name: kind for _, kinds in JOBS.values() for kind in kinds}
JOB_OF = {kind.name: job for job, (_, kinds) in JOBS.items() for kind in kinds}
STARTING_KERF = 0.5
_KERF = {"kerf": "Width of the cut it makes"}


def size_names(kind: str) -> Mapping[str, str]:
    return _KERF if KINDS[kind] is t.TenonSaw else KINDS[kind].sizes


def usual_sizes(kind: str) -> dict[str, float]:
    if KINDS[kind] is t.TenonSaw:
        return {"kerf": STARTING_KERF}
    return {name: getattr(KINDS[kind], name) for name in KINDS[kind].sizes}


def standard_tools() -> list[dict]:
    return [{"name": kind, "kind": kind, "sizes": {}, "model": None} for kind in KINDS]


def make_tool(entry: Mapping, models: Path) -> t.Tool:
    """Make a tool from its saved description. Standard tools are named after their type."""
    kind = KINDS[entry["kind"]]
    label = entry["name"] if entry["name"] != entry["kind"] else ""
    cad = models / f"{entry['model']}.step" if entry["model"] else None
    sizes = {name: value for name, value in entry["sizes"].items()}
    if kind is t.TenonSaw:
        return t.TenonSaw(sizes.get("kerf", STARTING_KERF), cad=cad, label=label)
    return kind(cad=cad, label=label, **sizes)


def make_toolbox(chosen: Mapping[str, t.Tool]) -> t.Toolbox:
    return t.Toolbox(**{job: tool for job, tool in chosen.items() if job != "saw"})
