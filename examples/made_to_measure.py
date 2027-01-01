"""A slatted stand of any size, as a design that is made to measure.

Run it from the repo folder:

    python examples/made_to_measure.py

It writes a booklet for two people with different tools to the output folder. Every size is the same in both. Only the way
each thing is done changes: one saws by hand, and the other has a mitre saw.

A ``Design`` says what can be chosen, such as its length, and how to work out and build the rest. WoodTorch doesn't come with any,
so that each can be kept in a package of its own, and shared or sold separately. Once that is installed beside
WoodTorch, plans can name it, and the Studio lists it in "Load design", under "Made to measure". A package offers one in its pyproject.toml:

    [project.entry-points."woodtorch.designs"]
    slatted_stand = "my_package:DESIGN"

This shows the software, not a tested design. Don't rely on it to hold weight.
"""

import math
from pathlib import Path

from woodtorch import Board, Project, missing_tools, save_instructions
from woodtorch.cutting_list import Batch, Section, plan_cuts
from woodtorch.designs import CountChoice, Design, SizeChoice, WoodChoice, WorkedOut
from woodtorch.jobs import Bore, ByHand, CheckDiagonals, Drive, Fixing, Measure, Picture, SpreadGlue, SquareLine
from woodtorch.placement import Frame
from woodtorch.project import Task, cutting_task
from woodtorch.tools import Clamp, DrillBits, DrillDriver, MitreSaw, Table, TenonSaw, Toolbox

GAP = 5.0, 30.0  # Between slats.
IN = 40.0  # Each rail, from the ends of the slats.
TRIM, KERF = 10.0, 3.0
SCREWS = 20.0, 25.0, 30.0, 35.0, 40.0, 45.0


def suits(thickness, width):
    return 15 <= thickness <= 25 and 30 <= width <= 100


def work_out(length=600.0, across=300.0, slats=None, timber_thickness=19.0, timber_width=38.0, timber_length=2400.0):
    """What the sizes come to, without building anything. The Studio does this often, so it must be quick."""
    if not suits(timber_thickness, timber_width):
        raise ValueError(f"The timber must be 15 to 25 mm thick and 30 to 100 mm wide, not {timber_thickness:g} x {timber_width:g} mm")
    most = timber_length - TRIM
    ranges = {"length": (200.0, most), "across": (2 * IN + 3 * timber_width, min(600.0, most))}
    for name, size, word in (("length", length, "long"), ("across", across, "wide")):
        least, longest = ranges[name]
        if not least <= size <= longest:
            raise ValueError(f"The stand would be {size:g} mm {word}, but it can only be {least:g} to {longest:g} mm with this timber")
    gap = lambda count: (length - count * timber_width) / (count - 1)
    fit = [count for count in range(2, math.floor(length / timber_width) + 1) if GAP[0] <= gap(count) <= GAP[1]]
    if slats is not None and slats not in fit:
        raise ValueError(f"{slats:g} slats would be {gap(slats):.0f} mm apart. Use {fit[0]} to {fit[-1]}, or leave it out to have it worked out")
    values = {
        "length": length, "across": across, "slats": int(slats or min(fit, key=lambda count: abs(gap(count) - 12))),
        "timber_thickness": timber_thickness, "timber_width": timber_width, "timber_length": timber_length,
    }
    notes = ("It is long for its two rails, so it may bend in the middle",) if length > 1200 else ()
    return WorkedOut(values, ranges, {"slats": {count: f"{count}, {gap(count):.0f} mm apart" for count in fit}}, {"timber_length": (timber_thickness, timber_width, timber_length)}, notes)


def slatted_stand(name="Slatted stand", *, toolbox=None, saw=None, **sizes):
    """Slats across two rails, to stand wet boots on."""
    length, across, slats, thick, wide, bought = work_out(**sizes).values.values()
    project = Project(name, toolbox)
    project.saw = saw = saw or TenonSaw(kerf=1.0)
    saws = [saw, *([project.toolbox.mitre_saw] if project.toolbox.mitre_saw else [])]
    kerf = max(KERF, *(one.kerf.item() for one in saws))

    # What to cut, and which length each piece comes from.
    sections = Section("rails", "timber", (Batch("Rail", 2, length),)), Section("slats", "timber", (Batch("Slat", slats, across),))
    cuts = plan_cuts(sections, {"timber": bought}, kerf=kerf, trim=TRIM)
    timber = lambda size: Board(size, wide, thick, "pine")
    stock = project.add_stock("timber", timber(bought), max(bar.number for one in cuts for bar in one.bars))

    # Where everything goes. The rails lie flat, with the slats on top of them.
    at = Frame.of((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    rail, slat = project.make("Rail", timber(length), 2), project.make("Slat", timber(across), slats)
    starts = [i * (length - wide) / (slats - 1) for i in range(slats)]
    low = IN, across - IN - wide
    for i, y in enumerate(low, 1):
        part = at.put(rail, (0, y, 0), 1, 2)
        project.place(f"rail {i}", rail, part.position, part.rotation)
    for i, x in enumerate(starts, 1):
        part = at.put(slat, (x, 0, thick), 2, -1)
        project.place(f"slat {i}", slat, part.position, part.rotation)
    size = 4.0, max(one for one in SCREWS if one <= 2 * thick - 5)
    screws = [Fixing((x + wide / 2, y + wide / 2, 2 * thick), (0.0, 0.0, -1.0), *size) for x in starts for y in low]

    # What to do, in order. Each job says what must result, and the tools decide how.
    rails, every = ("rail 1", "rail 2"), tuple(f"slat {i}" for i in range(1, slats + 1))
    lines = tuple(((x, y, thick), (x, y + wide, thick)) for x in starts[1:] for y in low)
    marks = ", ".join(f"{x:.0f}" for x in starts[1:])
    for one, title, piece in zip(cuts, ("Cut the rails", "Cut the slats"), ("Rail", "Slat")):
        project.do(cutting_task(f"cut_{one.section.name}", title, one, project.kit, whole=stock[0], called="timber", kerf=kerf, makes=[piece]))
    first = Picture(busy=("slat 1",))
    project.do(Task("holes", "Drill the slats", (
        Measure("Mark", f"Mark the middle of the slat's width, {IN + wide / 2:.0f} mm from each end.", first),
        Bore.at("Drill", "Clamp the slat over a scrap of wood. Make a hole at each mark.", first, screws[:2], ((4.0, None),), sink=True, also=("clamp",)),
    ), ByHand("Check", "A screw's head lies flush in each hole.", first), needs=(("Slat", slats),), times=slats, repeat=ByHand("Repeat", "Do the same to every slat.", Picture(busy=every))))
    project.do(Task("marks", "Mark the rails", (
        Measure("Measure", f"Mark one rail {marks} mm from one end.", Picture(busy=rails)),
        SquareLine("Draw", "Lay the rails side by side with their ends flush. Draw each line across both.", Picture(busy=rails, lines=lines)),
    ), ByHand("Check", "Both rails match.", Picture(busy=rails, lines=lines)), needs=(("Rail", 2),)))
    flat = Picture(busy=every, also=rails)
    corners = ((0, 0, 2 * thick), (length, 0, 2 * thick), (length, across, 2 * thick), (0, across, 2 * thick))
    crossed = Picture(busy=every, also=rails, lines=((corners[0], corners[2]), (corners[1], corners[3])))
    project.do(Task("join", "Fix the slats", (
        ByHand("Lay out", f"Lay the rails {low[1] - low[0] - wide:.0f} mm apart. Lay each slat on its line, with the first one flush with the rails' ends.", flat),
        Bore.at("Drill", "While it is still dry, drill down through the holes in each slat and into the rail.", flat, screws, ((2.5, size[1] - 2),)),
        SpreadGlue("Glue", "Take off one slat at a time. Spread glue on the rails where it goes, and press it back with its edge on the line.", flat),
        Drive.at("Screw", "Drive its two screws straight away. They hold it while the glue dries. Do the slats at the two ends first.", flat, screws),
        CheckDiagonals("Check it is square", "Do this after the first two slats.", crossed, math.hypot(length, across)),
    ), ByHand("Check", "It stands flat and doesn't rock.", flat), adds=(*rails, *every), needs=(("Rail", 2), ("Slat", slats)), note="Leave it flat for as long as the glue bottle says."))
    return project


DESIGN = Design("Slatted stand", "Slats across two rails, to stand wet boots on.", slatted_stand, work_out, (
    SizeChoice("Length", "length", "x"), SizeChoice("Width", "across", "y"), CountChoice("Slats", "slats"),
    WoodChoice("Timber", "pine", "timber_length", suits, ("timber_thickness", "timber_width")),
))

SIMPLE = Toolbox(bench=Table(), clamp=Clamp(count=2), drill=DrillDriver(), bits=DrillBits())
BETTER = Toolbox(bench=Table(), clamp=Clamp(count=2), drill=DrillDriver(), bits=DrillBits(), mitre_saw=MitreSaw(2.0))

if __name__ == "__main__":
    output = Path(__file__).resolve().parent.parent / "output"
    for kind, toolbox in (("simple", SIMPLE), ("better", BETTER)):
        project = slatted_stand(length=700, across=320, toolbox=toolbox)
        for missing in missing_tools(project):
            print(missing)
        print(f"Instructions saved to {save_instructions(project, output / f'slatted_stand_{kind}_tools.html')}")
