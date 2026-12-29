"""Two shelves held by triangular frames: a tour of what WoodTorch can do today.

Run it from the repo folder:

    python examples/shelves.py

It writes a picture-led instruction booklet to output/shelves.html. No CAD software
is needed. To work on a big table instead of a folding workbench, use
build(bench=Table()).

This shows the software, not a tested design. Don't rely on it to hold weight.
"""

from pathlib import Path

import torch

from woodtorch import (
    Board, FoldingWorkbench, Glue, Project, Screw, TenonSaw, Toolbox, missing_tools, rotation,
    save_instructions,
)

# Sizes in millimetres.
WIDTH, HEIGHT, DEPTH = 600.0, 700.0, 250.0
THICKNESS = 20.0
BATTEN = 40.0  # Width of the legs and rails.
SHELVES = {"lower": (200.0, 194.0), "upper": (430.0, 144.0)}  # Height of top, and depth.

# Which way a board points. x is left to right, y is front to back, z is up.
UPRIGHT = rotation("y", -90)
FRONT_TO_BACK = rotation("z", 90) @ rotation("x", 90)


def leg_angle():
    """Angle of the sloping leg, so that it just meets the upright leg at the top."""
    rise = torch.tensor(HEIGHT, dtype=torch.float64)
    run = torch.tensor(DEPTH - BATTEN, dtype=torch.float64)
    return torch.rad2deg(torch.atan2(rise, run) + torch.asin(BATTEN / torch.hypot(rise, run)))


def build(bench=None):
    toolbox = Toolbox(bench=bench or FoldingWorkbench())
    project = Project("Two shelves on triangular frames", toolbox)
    saw, glue = TenonSaw(kerf=0.5), Glue()
    slope = leg_angle()
    sine, tangent = torch.sin(torch.deg2rad(slope)), torch.tan(torch.deg2rad(slope))

    # The top edge of each rail, and how far back the sloping leg is at that height.
    rail_tops = {"lower rail": SHELVES["lower"][0] - THICKNESS, "top block": HEIGHT}
    rail_tops["upper rail"] = SHELVES["upper"][0] - THICKNESS
    rail_fronts = {name: top / tangent for name, top in rail_tops.items()}

    # Choose which board each part comes from. The instructions say when to cut it.
    batten = project.add_stock("batten 1", Board(2400, BATTEN, THICKNESS, "pine"))
    upright, batten = project.cut(saw, batten, at=HEIGHT, name="upright leg", times=2)
    rails = {}
    for name, front in rail_fronts.items():
        rails[name], batten = project.cut(saw, batten, at=DEPTH - front, name=name, times=2)
    batten = project.add_stock("batten 2", Board(2400, BATTEN, THICKNESS, "pine"))
    _, batten = project.cut(saw, batten, at=10, angle=slope, name=None)
    sloping, _ = project.cut(
        saw, batten, at=HEIGHT / sine, angle=slope, name="sloping leg", times=2
    )
    shelves = {}
    for level, (_, depth) in SHELVES.items():
        board = project.add_stock(f"{level} shelf board", Board(1200, depth, THICKNESS, "pine"))
        shelves[level], _ = project.cut(saw, board, at=WIDTH - 2 * THICKNESS, name=f"{level} shelf")

    # Say where everything goes. The right side is a mirror image of the left.
    with project.mirrored("left", "right", at=WIDTH / 2):
        project.place("left upright leg", upright, (THICKNESS, DEPTH - BATTEN, 0), UPRIGHT)
        tilt = rotation("x", slope - 90) @ UPRIGHT
        project.place("left sloping leg", sloping, (THICKNESS, 0, 0), tilt)
        for name, top in rail_tops.items():
            position = (THICKNESS, rail_fronts[name], top - BATTEN)
            project.place(f"left {name}", rails[name], position, FRONT_TO_BACK)
    for level, (top, depth) in SHELVES.items():
        position = (THICKNESS, DEPTH - depth, top - THICKNESS)
        project.place(f"{level} shelf", shelves[level], position)

    def screw_point(leg, rail):
        """The middle of the place where a leg crosses a rail."""
        middle = rail_tops[rail] - BATTEN / 2
        back_of_sloping_leg = middle / tangent + BATTEN / sine
        y = {
            "upright leg": DEPTH - BATTEN / 2,
            "sloping leg": (rail_fronts[rail] + back_of_sloping_leg) / 2,
        }[leg]
        return THICKNESS, y, middle

    def join_frame(legs, rails):
        """Glue and screw legs to rails, all in one step."""
        with project.mirrored("left", "right", at=WIDTH / 2):
            project.join(
                [f"left {leg}" for leg in legs], [f"left {rail}" for rail in rails],
                glue=glue, screw=Screw(length=35, diameter=4),
                at=[screw_point(leg, rail) for leg in legs for rail in rails],
            )

    def join_shelf(level):
        top, depth = SHELVES[level]
        points = [
            (1.5 * THICKNESS, y, top - THICKNESS) for y in (DEPTH - depth + 45, DEPTH - 45)
        ]
        with project.mirrored("left", "right", at=WIDTH / 2):
            project.join(
                f"{level} shelf", f"left {level} rail", screw=Screw(length=50, diameter=4), at=points
            )

    # Put it together from the bottom up, so that there is always room for the drill.
    project.section("Make the two frames")
    join_frame(["upright leg"], ["lower rail", "top block"])
    join_frame(["sloping leg"], ["lower rail", "top block"])
    project.section("Add the lower shelf")
    join_shelf("lower")
    project.section("Add the upper shelf")
    join_frame(["upright leg", "sloping leg"], ["upper rail"])
    join_shelf("upper")
    return project

if __name__ == "__main__":
    output = Path(__file__).resolve().parent.parent / "output" / "shelves.html"
    shelves = build()
    # Put None for a tool in the toolbox above, such as clamp=None, to see what it is needed for.
    missing = missing_tools(shelves)
    for tool in missing:
        print(tool)
    if not missing:
        print(f"Instructions saved to {save_instructions(shelves, output)}")
