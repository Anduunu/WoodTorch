"""Make the sheet that explains each primitive operation: docs/operations.md and its pictures.

Run this after changing an operation, or adding one:

    python scripts/make_operations_sheet.py

The sheet runs its own snippets, so its numbers are what WoodTorch really gives. Each section
has the code, pictures from the real geometry and CAD models, and the data before and after.
"""

import base64
from dataclasses import dataclass, replace
from pathlib import Path

import torch

import woodtorch
from woodtorch import Board, PlacedBoard, Project
from woodtorch.clamping import shared_area
from woodtorch.connections import Joint
from woodtorch.guides import GLUE, Action, axes, lean, make_cards, tool_item, wood
from woodtorch.guides.drawing._tip import _tip
from woodtorch.guides.drawing._wavy_line import _wavy_line
from woodtorch.mesh import join, screw_mesh, strip, vector
from woodtorch.render import Arrow, Item, Mark, Measure, Scene
from woodtorch.render.colours import INK
from woodtorch.render.notes._write import _write
from woodtorch.tools import GlueBottle

DOCS = Path(__file__).resolve().parents[1] / "docs"
UP = vector(0, 0, 1)
FRONT = vector(0, -1, 0)

CUT = """
from woodtorch import Board, TenonSaw

board = Board(length=600, width=90, thickness=20, wood="pine")
saw = TenonSaw(kerf=0.5)

piece, offcut = saw.cut(board, at=350)
"""

ANGLED = """
sloping, rest = saw.cut(board, at=350, angle=120)
"""

PLACE = """
from woodtorch import Board, PlacedBoard, contacts, rotation

rail = PlacedBoard(Board(length=300, width=40, thickness=40, wood="pine"))
leg = PlacedBoard(
    Board(length=300, width=40, thickness=20, wood="pine"),
    position=(40, 0, 40),
    rotation=rotation("z", 90),
)
touching = contacts(leg, rail)
"""

GLUING = """
from woodtorch import Glue

glued = Glue().join(leg, "bottom", rail, "top")
"""

SCREWING = """
from woodtorch import Screw

screwed = Screw(length=50, diameter=4).join(leg, "bottom", rail, "top", at=(20, 20, 40))
"""

HELPING = """
from woodtorch import Project, TenonSaw

project = Project("Corner")
saw = TenonSaw(kerf=0.5)
leg_wood = project.add_stock("leg wood", Board(length=700, width=40, thickness=20, wood="pine"))
rail_wood = project.add_stock("rail wood", Board(length=700, width=40, thickness=40, wood="pine"))
leg_piece, _ = project.cut(saw, leg_wood, at=300, name="leg")
rail_piece, _ = project.cut(saw, rail_wood, at=300, name="rail")

project.place("rail", rail_piece, (0, 0, 0))
project.place("leg", leg_piece, (40, 0, 40), rotation("z", 90))
project.join("leg", "rail", glue=Glue(), screw=Screw(length=50, diameter=4), at=[(20, 20, 40)])
"""

# The steps in the instructions that help with an operation, and what each is worked out from.
HELPERS = {
    "Measure": "The cut's `at`, which is the piece's `length`. A sloping cut also gets a mark at `far_length` on the far edge.",
    "Draw": "The cut's `angle`. A square line uses a try square, and a sloping one joins the two marks with a ruler.",
    "Mark": "The screw's `x`, `y` and `z`, measured from the nearest end and edge of the top board.",
    "Clamp": "The two faces that touch, and the clamps in the toolbox. The clamps chosen are kept in the step's `clamps`.",
    "Drill": "The screw's `length`, and the same place as its mark.",
}


@dataclass(frozen=True, eq=False)
class Words:
    """A name written on a picture, with a line to ``to`` if it is beside what it names."""

    point: torch.Tensor
    text: str
    to: torch.Tensor | None = None

    def points(self):
        return [self.point]

    def draw(self, camera):
        x, y = camera.spot(self.point)
        line = ""
        if self.to is not None:
            to_x, to_y = camera.spot(self.to)
            line = f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{to_x:.1f}" y2="{to_y:.1f}" stroke="{INK}"/>'
            line += f'<circle cx="{to_x:.1f}" cy="{to_y:.1f}" r="3" fill="{INK}"/>'
        return line + _write(x, y, self.text, 17)


def run_snippets() -> dict:
    """Everything that the snippets make, by name."""
    made: dict = {}
    for snippet in (CUT, ANGLED, PLACE, GLUING, SCREWING, HELPING):
        exec(snippet, made)
    return made


def helping_actions(project: Project) -> dict[str, Action]:
    """The first of each helping step in the real instructions, by name."""
    actions = [action for _, card in make_cards(project) for action in card.actions]
    return {name: next(action for action in actions if action.name == name) for name in HELPERS}


# Data as words


def show(value: object) -> str:
    if isinstance(value, torch.Tensor):
        if value.dim() == 2:
            return "<br>".join(f"`[{', '.join(show(v) for v in row)}]`" for row in value)
        if value.dim() == 1:
            return f"({', '.join(show(v) for v in value)})"
        return f"{round(value.item(), 3) + 0.0:g}"
    if isinstance(value, tuple):
        return f"({', '.join(show(v) for v in value)})"
    return str(value)


def table(headings: list[str], rows: list[list[str]]) -> str:
    lines = [headings, ["---"] * len(headings), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def boards_table(boards: dict[str, Board], names: dict[Board, str]) -> str:
    fields = ("length", "width", "thickness", "start_angle", "end_angle")
    rows = [[f"`{field}`", *(show(getattr(b, field)) for b in boards.values())] for field in fields]
    rows.append(["`wood`", *(b.wood.name for b in boards.values())])

    def origin(board: Board) -> str:
        made = board.made_by
        if made is None:
            return "None"
        return f'`"{made.kind}"` of {names[made.inputs[0]]}, output {board.output_index}'

    rows.append(["`made_by`", *(origin(b) for b in boards.values())])
    rows.append(["*worked out:* `far_length`", *(show(b.far_length) for b in boards.values())])
    return table(["", *(f"`{name}`" for name in boards)], rows)


def joint_table(joint: Joint, params: str) -> str:
    return table(["`Joint`", "Value"], [
        ["`kind`", f'`"{joint.kind}"`'],
        ["`parts`", "(`leg`, `rail`)"],
        ["`faces`", f"`{joint.faces}`"],
        [f"`params`{params}", f"`{show(joint.params)}`"],
        ["`advice.rating`", joint.advice.worst.name],
        ["`advice.reason`", joint.advice.reason],
    ])


def write_sheet(made: dict) -> str:
    boards = {name: made[name] for name in ("board", "piece", "offcut", "sloping", "rest")}
    names = {board: f"`{name}`" for name, board in boards.items()}
    pick = lambda *chosen: boards_table({name: boards[name] for name in chosen}, names)
    cut, sloped = made["piece"].made_by, made["sloping"].made_by
    pairs = ", ".join(f"`{pair}`" for pair in made["touching"])
    code = lambda text: f"```python\n{text.strip()}\n```"
    pictures = lambda *files: "\n".join(f'<img src="operations/{f}.svg" alt="{alt}" width="49%">' for f, alt in files)
    placed = table(["`PlacedBoard`", "`rail`", "`leg`"], [
        ["`board`", *(f"{show(made[n].board.length)} x {show(made[n].board.width)} x {show(made[n].board.thickness)} mm" for n in ("rail", "leg"))],
        ["`position`", *(show(made[n].position) for n in ("rail", "leg"))],
        ["`rotation`", *(show(made[n].rotation) for n in ("rail", "leg"))],
    ])
    helping = helping_actions(made["project"])
    steps = "\n\n".join(
        f"### {name}\n\n{pictures((f'helper-{name.lower()}', action.caption.split('. ')[0]))}\n\n"
        f"> {action.caption}\n\n**Worked out from:** {HELPERS[name]}"
        for name, action in helping.items()
    )
    return f"""# Primitive operations

<!-- Made by scripts/make_operations_sheet.py. Change that, not this. -->

Everything that WoodTorch can do to wood today, with the data before and after. All sizes are in
millimetres and angles in degrees. Every number is a PyTorch tensor, shown here as a plain number.

| Operation | Takes | Gives | Changes the wood? |
| --- | --- | --- | --- |
| [Cut](#cut) | 1 `Board` | 2 new `Board`s | Yes |
| [Glue](#glue) | 2 `PlacedBoard`s and a face of each | 1 `Joint` | No |
| [Screw](#screw) | 2 `PlacedBoard`s, a face of each and a point | 1 `Joint` | No |

Operations never change what they are given.

[Pencil marks and other helping steps](#pencil-marks-and-other-helping-steps), such as clamping and
drilling, aren't operations. They are worked out from these three.

## The board

Every operation starts from a `Board`. Its shape is five numbers: `length`, `width`, `thickness`,
`start_angle` and `end_angle`. The corners and the six faces are worked out from them.

{pictures(("board", "A board with its six faces named"))}

`length` is measured along the reference edge. An angle of 90 is square. Less than 90 leans
towards the end as it crosses the board, and more than 90 leans back towards the start.

## Cut

Saw straight through a board, from one long edge to the other.

{code(CUT)}

{pictures(("cut-before", "A saw cutting a board"), ("cut-after", "The piece and the offcut"))}

**The boards, before and after**

{pick("board", "piece", "offcut")}

**The record of the cut**, which both new boards share as `made_by`

{table(["`Operation`", "Value"], [
    ["`kind`", f'`"{cut.kind}"`'], ["`inputs`", f"({names[cut.inputs[0]]},)"],
    ["`params`: at, angle, kerf", f"`{show(cut.params)}`"],
])}

The piece is exactly the length asked for. The kerf, which is the wood turned to sawdust, comes out of
the offcut.

### Cut at an angle

{code(ANGLED)}

{pictures(("angled-before", "A saw cutting a board at an angle"), ("angled-after", "The two sloping pieces"))}

{pick("board", "sloping", "rest")}

The record is the same kind, with `params` of `{show(sloped.params)}`. An angled saw takes more than its
kerf from the edge: `kerf / sin(angle)`, which is {show(sloped.params[2] / torch.sin(torch.deg2rad(sloped.params[1])))} here.

**Can't do yet:** stop part of the way through, tilt the blade, or cut along the length.

## Placing boards

Joining needs to know where boards are, so each is first given a place in 3D. This isn't work on the
wood. It makes the `rail` and `leg` used below.

{code(PLACE)}

{pictures(("placed", "A leg resting across the end of a rail"))}

{placed}

`contacts` finds the faces that touch, here {pairs}: the leg's first, then the rail's. Faces are
named on the board itself, so they keep their names when it is turned.

## Glue

Glue two touching faces together.

{code(GLUING)}

{pictures(("glue-before", "Glue spread where the boards will touch"), ("glue-after", "The leg pressed onto the rail"))}

{joint_table(made["glued"], ": none")}

**Doesn't record:** how much glue, or the clamps. A `Project` chooses the clamps and refuses glue where
none can reach.

## Screw

Drive a screw through the first board and into the second, square to the faces.

{code(SCREWING)}

{pictures(("screw-before", "A screw above the leg and rail"), ("screw-after", "The joint cut open to show the screw inside"))}

{joint_table(made["screwed"], ": x, y, z, length, diameter")}

The point is where the screw crosses from one board into the other, not where its head is. The second
picture is cut open there: {show(made["leg"].board.thickness)} mm of the screw is in the leg, and the other {show(made["screwed"].params[3] - made["leg"].board.thickness)} mm holds the rail.

**Doesn't record:** the hole. Both boards keep their original shape, and the pilot hole is only in the
instructions.

## Pencil marks and other helping steps

A woodworker also has to mark, clamp and drill. WoodTorch adds these steps when it writes the instructions,
so there is nothing for you to call and they don't change a board. This project makes the same corner as above:

{code(HELPING)}

These are its real pictures and words. **A** is the leg and **B** is the rail. Marks are drawn in red because
red means "do this now", but yours will be in pencil.

{steps}
"""


# Pictures


def cut_scenes(made: dict, name: str, piece: str, offcut: str) -> dict[str, Scene]:
    names, (piece, offcut) = (piece, offcut), (made[piece], made[offcut])
    board, (at, angle, kerf) = made["board"], (p.item() for p in piece.made_by.params)
    width, thick = board.width.item(), board.thickness.item()
    whole, far = PlacedBoard(board), piece.far_length.item()
    across = vector(far - at, width, 0)
    across = across / across.norm()
    level = axes(across, torch.linalg.cross(UP, across), UP)
    middle = vector((at + far) / 2 + kerf / 2, width / 2, thick * 0.45)
    saw = tool_item(made["saw"], middle, level @ _tip(8))
    top = lambda x, y=0.0: vector(x, y, thick)
    gap = 70
    b = PlacedBoard(offcut, (at + gap, 0, 0))
    after = [Measure(top(0), top(at), FRONT, show(piece.length), 26),
             Measure(top(at + gap), top(at + gap + offcut.length.item()), FRONT, show(offcut.length), 26)]
    after += [Words(top(at / 2, width / 2), names[0]), Words(top(at + gap + 125, width / 2), names[1])]
    if angle != 90:
        after.append(Measure(top(0, width), top(far, width), -FRONT, show(piece.far_length), 22))
    return {
        f"{name}-before": Scene(
            [wood(whole.corners), saw], [Measure(top(0), top(at), FRONT, f"at = {at:g}", 26)], [whole.corners, saw.mesh.points],
        ),
        f"{name}-after": Scene([wood(PlacedBoard(piece).corners), wood(b.corners, bright=False)], after),
    }


def scenes(made: dict) -> dict[str, Scene]:
    helping = {f"helper-{name.lower()}": action.scene for name, action in helping_actions(made["project"]).items()}
    board, rail, leg = PlacedBoard(made["board"]), made["rail"], made["leg"]
    faces = {name: face.corners.mean(0) for name, face in board.faces.items()}
    # Each name is beside the board. Lines to hidden faces stop at the nearest edge that shows.
    edges = {"bottom": vector(430, 0, 0), "far_edge": vector(250, 90, 20), "end": vector(600, 60, 20)}
    away = {
        "top": vector(0, 0, 90), "bottom": vector(20, -60, -40), "far_edge": vector(-40, 50, 60),
        "end": vector(50, 30, 40), "start": vector(-60, -20, -30), "reference_edge": vector(-60, -60, -50),
    }
    hidden = {"bottom": "bottom (underneath)", "far_edge": "far_edge (behind)", "end": "end (behind)"}
    named = [
        Words(edges.get(name, middle) + away[name], hidden.get(name, name), edges.get(name, middle))
        for name, middle in faces.items()
    ]
    lift = vector(0, 0, 90)
    raised = leg.moved(lift)
    on_rail, under_leg = rail.faces["top"].corners, leg.faces["bottom"].corners
    area = shared_area(on_rail, under_leg)
    if area.shape[-1] == 2:
        area = torch.cat([area, on_rail[:1, 2:].expand(len(area), 1)], -1)
    line = _wavy_line(area)
    bead = join([strip(p, q, 4, 2.5, GLUE) for p, q in zip(line, line[1:])])
    bead = Item(replace(bead, faces=torch.zeros_like(bead.faces), bodies=torch.zeros_like(bead.faces)), look="colour")
    bottle = tool_item(GlueBottle(), line[-1] + vector(0, 0, 3), lean(vector(1, 0.5, 0), 35))
    x, y, z, length, diameter = (p.item() for p in made["screwed"].params)
    head = z + leg.board.thickness.item()
    screw = screw_mesh(length, diameter)

    def opened(part: PlacedBoard) -> torch.Tensor:
        """The part's corners, with everything in front of the screw taken away."""
        corners = part.corners.clone()
        corners[:, 1] = corners[:, 1].clamp(min=y)
        return corners

    near = [vector(a, b, c) for a in (0, 130) for b in (0, 130) for c in (0, 60)]
    joined = [wood(rail.corners), wood(leg.corners)]
    return {
        "board": Scene([wood(board.corners)], named),
        **cut_scenes(made, "cut", "piece", "offcut"),
        **cut_scenes(made, "angled", "sloping", "rest"),
        "placed": Scene(joined, [
            Words(vector(200, 20, 40), "rail"), Words(vector(20, 200, 60), "leg"),
        ]),
        "glue-before": Scene([wood(rail.corners), wood(raised.corners, bright=False), bead, bottle], [
            Arrow(vector(20, 130, 128), vector(20, 130, 65)),
        ], [vector(*p) for p in ((0, 0, 0), (200, 0, 0), (0, 200, 150), (150, 0, 200))]),
        "glue-after": Scene(joined, [Words(vector(110, -60, 60), "glued here", vector(20, 0, 40))], near),
        "screw-before": Scene([*joined, Item(screw.moved(vector(x, y, head + 25)))], [
            Mark(vector(x, y, head)),
        ], [*near, vector(x, y, head + 25 + length)]),
        "screw-after": Scene([wood(opened(rail)), wood(opened(leg), bright=False), Item(screw.moved(vector(x, y, head - length)))], [
            Mark(vector(x, y, z)),
            Measure(vector(0, y, z), vector(0, y, head), vector(-1, 0, 0), show(leg.board.thickness), 26),
            Measure(vector(0, y, head - length), vector(0, y, z), vector(-1, 0, 0), show(vector(length)[0] - leg.board.thickness), 26),
        ], [*(vector(a, y, c) for a in (-25, 110) for c in (0, 60))]),
        **helping,
    }


def standalone(svg: str) -> str:
    """Make a picture that works as its own file, with the booklet's lettering inside."""
    font = Path(woodtorch.__file__).with_name("fonts") / "comic-mono.woff"
    data = base64.b64encode(font.read_bytes()).decode()
    style = f'<style>@font-face{{font-family:"Comic Mono";src:url(data:font/woff;base64,{data})}}text{{font-family:"Comic Mono",monospace}}</style>'
    start, rest = svg.split(">", 1)
    return f'{start} xmlns="http://www.w3.org/2000/svg">{style}{rest}\n'


if __name__ == "__main__":
    everything = run_snippets()
    (DOCS / "operations").mkdir(exist_ok=True)
    (DOCS / "operations.md").write_text(write_sheet(everything), encoding="utf-8", newline="\n")
    for file, scene in scenes(everything).items():
        picture = standalone(scene.svg(620, 380, file.replace("-", ", "), margin=48))
        (DOCS / "operations" / f"{file}.svg").write_text(picture, encoding="utf-8", newline="\n")
        print(f"Drew {file}")
