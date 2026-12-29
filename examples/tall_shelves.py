"""Five shelves between two sides: how to repeat work, so that the instructions stay short.

Run it from the repo folder:

    python examples/tall_shelves.py

It writes a booklet to output/tall_shelves.html. The five matching shelves are cut all
at once, and fitting them is explained once.

This shows the software, not a tested design. Don't rely on it to hold weight.
"""

from pathlib import Path

from woodtorch import Board, Glue, Project, Screw, TenonSaw, rotation, save_instructions

# Sizes in millimetres.
WIDTH, HEIGHT, DEPTH = 800.0, 1650.0, 184.0
THICKNESS = 19.0
BATTEN = 38.0  # The battens under each end of a shelf are square.
SHELVES, FIRST, SPACING = 5, 150.0, 340.0  # How many, the height of the first, and from each to the next.


def build(shelves=SHELVES):
    project = Project("Tall shelves")
    saw, glue = TenonSaw(kerf=0.5), Glue()

    # Each cut starts a new board when the last one is too short.
    boards = project.add_stock("shelf board", Board(2400, DEPTH, THICKNESS, "pine"), count=4)
    side, boards = project.cut(saw, boards, at=HEIGHT, name="side", times=2)
    shelf, _ = project.cut(saw, boards, at=WIDTH - 2 * THICKNESS, name="shelf", times=shelves)
    strip = project.add_stock("batten", Board(2400, BATTEN, BATTEN, "pine"))
    batten, _ = project.cut(saw, strip, at=DEPTH, name="batten", times=2 * shelves)

    upwards = {"times": shelves, "by": (0, 0, SPACING)}
    screw_places = (40, DEPTH - 40)

    with project.mirrored("left", "right", at=WIDTH / 2):
        project.place("left side", side, (THICKNESS, 0, 0), rotation("y", -90))
        project.section("Fix the battens to the sides")
        with project.repeated(**upwards):
            corner = (THICKNESS + BATTEN, 0, FIRST - BATTEN)
            project.place("left batten 1", batten, corner, rotation("z", 90))
            project.join(
                "left side", "left batten 1", glue=glue, screw=Screw(length=45, diameter=4),
                at=[(THICKNESS, y, FIRST - BATTEN / 2) for y in screw_places],
            )

    project.section("Add the shelves")
    with project.repeated(**upwards):
        project.place("shelf 1", shelf, (THICKNESS, 0, FIRST))
        ends = (THICKNESS + BATTEN / 2, WIDTH - THICKNESS - BATTEN / 2)
        project.join(
            "shelf 1", ["left batten 1", "right batten 1"], glue=glue,
            screw=Screw(length=40, diameter=4), at=[(x, y, FIRST) for x in ends for y in screw_places],
        )
    return project


if __name__ == "__main__":
    output = Path(__file__).resolve().parent.parent / "output" / "tall_shelves.html"
    print(f"Instructions saved to {save_instructions(build(), output)}")
