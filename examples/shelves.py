"""Two shelves held by triangular frames: a tour of what WoodTorch can do today.

Run it from the repo folder:

    python examples/shelves.py

It cuts every part from stock boards, joins them and writes step-by-step
instructions, with a drawing for each step, to output/shelves.html.

This shows the software, not a tested design. Don't rely on it to hold weight.
"""

from pathlib import Path

import torch

from woodtorch import Board, Glue, Project, Screw, TenonSaw, rotation, save_instructions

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


def build():
    project = Project("Two shelves on triangular frames")
    saw, glue = TenonSaw(kerf=0.5), Glue()
    slope = leg_angle()
    sine, tangent = torch.sin(torch.deg2rad(slope)), torch.tan(torch.deg2rad(slope))

    # The top edge of each rail, and how far back the sloping leg is at that height.
    rail_tops = {f"{level} rail": top - THICKNESS for level, (top, _) in SHELVES.items()}
    rail_tops["top block"] = HEIGHT
    rail_fronts = {name: top / tangent for name, top in rail_tops.items()}

    # Cut the parts.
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

    # Build the left frame. The right one is its mirror image.
    screw = Screw(length=35, diameter=4)
    with project.mirrored("left", "right", at=WIDTH / 2):
        project.place("left upright leg", upright, (THICKNESS, DEPTH - BATTEN, 0), UPRIGHT)
        tilt = rotation("x", slope - 90) @ UPRIGHT
        project.place("left sloping leg", sloping, (THICKNESS, 0, 0), tilt)
        for name, top in rail_tops.items():
            position = (THICKNESS, rail_fronts[name], top - BATTEN)
            project.place(f"left {name}", rails[name], position, FRONT_TO_BACK)

        for name, top in rail_tops.items():
            at = (THICKNESS, DEPTH - BATTEN / 2, top - BATTEN / 2)
            project.join("left upright leg", f"left {name}", glue=glue, screw=screw, at=[at])
        for name, top in rail_tops.items():
            middle = top - BATTEN / 2
            back_of_leg = middle / tangent + BATTEN / sine
            at = (THICKNESS, (rail_fronts[name] + back_of_leg) / 2, middle)
            project.join("left sloping leg", f"left {name}", glue=glue, screw=screw, at=[at])

    # Rest the shelves on the rails and screw down into them.
    screw = Screw(length=50, diameter=4)
    for level, (top, depth) in SHELVES.items():
        name, underside = f"{level} shelf", top - THICKNESS
        project.place(name, shelves[level], (THICKNESS, DEPTH - depth, underside))
        with project.mirrored("left", "right", at=WIDTH / 2):
            points = [(1.5 * THICKNESS, y, underside) for y in (DEPTH - depth + 45, DEPTH - 45)]
            project.join(
                name, f"left {level} rail", screw=screw, at=points,
                note="The rail or block above leaves little room for a drill. "
                "A short screwdriver will help.",
            )
    return project


if __name__ == "__main__":
    output = Path(__file__).resolve().parent.parent / "output" / "shelves.html"
    print(f"Instructions saved to {save_instructions(build(), output)}")
