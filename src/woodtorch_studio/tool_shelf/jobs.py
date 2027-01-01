from __future__ import annotations

from woodtorch import tools as t

STARTING_KERF = 0.5

# Each job in a toolbox, what to call it, and the ordinary tools that can do it. The first is
# used first.
JOBS: dict[str, tuple[str, tuple[t.Tool, ...]]] = {
    "saw": ("Sawing", (t.TenonSaw(STARTING_KERF),)),
    "machine_saw": ("Sawing by machine", (t.BandSaw(1.0),)),
    "bench": ("Working on", (t.FoldingWorkbench(), t.Table())),
    "tape": ("Measuring", (t.TapeMeasure(),)),
    "pencil": ("Marking", (t.Pencil(),)),
    "square": ("Square lines", (t.TrySquare(),)),
    "ruler": ("Sloping lines", (t.Ruler(),)),
    "clamp": ("Clamping", t.CLAMPS),
    "drill": ("Drilling", (t.Drill(), t.DrillDriver())),
    "bits": ("Sizes of hole", (t.DrillBits(),)),
    "screwdriver": ("Screwing", (t.Screwdriver(),)),
    "glue": ("Gluing", (t.GlueBottle(),)),
    "mitre_saw": ("Sawing ends square", (t.MitreSaw(2.0),)),
    "chisel": ("Slicing notches flat", (t.Chisel(),)),
    "hammer": ("Tapping in", (t.Hammer(),)),
}
KINDS = {tool.name: tool for _, tools in JOBS.values() for tool in tools}
JOB_OF = {tool.name: job for job, (_, tools) in JOBS.items() for tool in tools}
NOT_USED_YET = ("machine_saw",)  # Drawn in the workshop, but instructions can't use them. They are never chosen.
EXTRA = ("bits", "mitre_saw", "chisel", "hammer")  # Few designs need these, so nobody starts with them.
USES_ALL = ("bench", "clamp")  # Each step uses the first of these that suits it.
COUNTED = ("clamp",)  # Tools for these say how many the person ``have``, because a step can use several.
