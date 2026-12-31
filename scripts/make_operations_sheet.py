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
from woodtorch import Board, PlacedBoard, Project, rank_saws
from woodtorch.clamping import shared_area
from woodtorch.connections import Joint
from woodtorch.cuts import Cut
from woodtorch.guides import GLUE, Action, axes, hold_items, lean, make_cards, tool_item, wood
from woodtorch.guides.drawing._tip import _tip
from woodtorch.guides.drawing._wavy_line import _wavy_line
from woodtorch.holding import Hold, first_hold, nowhere_to_hold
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

FROM_END = """
from woodtorch import Cut

tail, body = saw.cut(board, Cut(into="top", measured_from="end", at=200))
"""

LENGTHWAYS = """
strip, wider = saw.cut(board, Cut(into="top", measured_from="reference_edge", at=40))
"""

ADVICE = """
across = saw.advice(board, Cut(into="top", measured_from="start", at=350))
along = saw.advice(board, Cut(into="top", measured_from="reference_edge", at=40))
through = saw.advice(board, Cut(into="start", measured_from="bottom", at=10))
"""

SLOPING_STRIPS = """
near, beyond = saw.cut(sloping, Cut(into="top", measured_from="reference_edge", at=40))
"""

RANKING = """
from woodtorch import BandSaw, rank_saws

saws = [saw, BandSaw(kerf=1)]
ranked = rank_saws(saws, board, Cut(into="top", measured_from="reference_edge", at=40))
easiest, advice = ranked[0]
"""

HOLDING_WOOD = """
from woodtorch import FoldingWorkbench, Table, Toolbox
from woodtorch.holding import first_hold

toolbox = Toolbox(bench=Table(), other_benches=(FoldingWorkbench(),))
hold = first_hold(board, Cut(into="top", measured_from="start", at=350), toolbox)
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
    for snippet in (CUT, ANGLED, FROM_END, LENGTHWAYS, SLOPING_STRIPS, ADVICE, RANKING, HOLDING_WOOD, PLACE, GLUING, SCREWING, HELPING):
        exec(snippet, made)
    return made


def hold_for(made: dict, piece: Board) -> Hold:
    """How the wood is held for the cut that made this piece."""
    cut = piece.made_by
    at, angle, _ = cut.params
    return first_hold(cut.inputs[0], Cut(*cut.faces, at, angle), made["toolbox"])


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


def fold(title: str, text: str) -> str:
    """Text that is hidden until someone chooses its title. The empty lines let it hold tables and code."""
    return f"<details>\n<summary><b>{title}</b></summary>\n\n{text.strip()}\n\n</details>"


def cut_table(piece: Board, names: dict[Board, str]) -> str:
    cut = piece.made_by
    return table(["`Operation`", "Value"], [
        ["`kind`", f'`"{cut.kind}"`'],
        ["`inputs`", f"({names[cut.inputs[0]]},)"],
        ["`faces`: into, measured_from", f"`{cut.faces}`"],
        ["`params`: at, angle, kerf", f"`{show(cut.params)}`"],
    ])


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
    cuts = ("board", "piece", "offcut", "sloping", "rest", "tail", "body", "strip", "wider", "near", "beyond")
    boards = {name: made[name] for name in cuts}
    names = {board: f"`{name}`" for name, board in boards.items()}
    saw = made["saw"]
    pick = lambda *chosen: boards_table({name: boards[name] for name in chosen}, names)
    sloped = made["sloping"].made_by
    pairs = ", ".join(f"`{pair}`" for pair in made["touching"])
    code = lambda text: f"```python\n{text.strip()}\n```"
    pictures = lambda *files: "\n".join(f'<img src="operations/{f}.svg" alt="{alt}" width="49%">' for f, alt in files)
    placed = table(["`PlacedBoard`", "`rail`", "`leg`"], [
        ["`board`", *(f"{show(made[n].board.length)} x {show(made[n].board.width)} x {show(made[n].board.thickness)} mm" for n in ("rail", "leg"))],
        ["`position`", *(show(made[n].position) for n in ("rail", "leg"))],
        ["`rotation`", *(show(made[n].rotation) for n in ("rail", "leg"))],
    ])
    helping = helping_actions(made["project"])

    the_board = fold("The five numbers and six faces", f"""
{pictures(("board", "A board with its six faces named"))}

`length` is measured along the reference edge. An angle of 90 is square. Less than 90 leans
towards the end as it crosses the board, and more than 90 leans back towards the start.
""")

    describing = fold("How a cut is described", f"""
A `Cut` says where the line is, using the names of the board's faces:

{table(["`Cut`", "Meaning"], [
    ["`into`", "The face that the saw goes in through"],
    ["`measured_from`", "The face to measure from. The cut runs level with it"],
    ["`at`", "How far the line is from that face"],
    ["`angle`", "90 is square. Only cuts across the board, through its top or bottom, can have another angle"],
])}

`saw.cut(board, at=350)` is a short way to write the most common one, `Cut(into="top", measured_from="start", at=350)`.

The first board returned is on the side that you measured from, and is exactly the size asked for. The kerf, which
is the wood turned to sawdust, comes out of the other one. Both keep their faces' names, and their grain still
runs along `length`.

A cut doesn't say how the wood is held. That is worked out from the tools that you have.
""")

    across = fold("Across the board", f"""
{code(CUT)}

{pictures(("cut-before", "A saw cutting a board"), ("cut-after", "The piece and the offcut"))}

**The boards, before and after**

{pick("board", "piece", "offcut")}

**The record of the cut**, which both new boards share as `made_by`

{cut_table(made["piece"], names)}
""")

    angled = fold("Across the board, at an angle", f"""
{code(ANGLED)}

{pictures(("angled-before", "A saw cutting a board at an angle"), ("angled-after", "The two sloping pieces"))}

{pick("board", "sloping", "rest")}

{cut_table(made["sloping"], names)}

An angled saw takes more than its kerf from the edge: `kerf / sin(angle)`, which is
{show(sloped.params[2] / torch.sin(torch.deg2rad(sloped.params[1])))} here.
""")

    from_end = fold("Across the board, measured from the other end", f"""
Use this when the piece you want is at the end of the board.

{code(FROM_END)}

{pictures(("from-end-before", "A saw cutting a board, measured from its end"), ("from-end-after", "The end piece is the exact one"))}

{pick("board", "tail", "body")}

{cut_table(made["tail"], names)}
""")

    lengthways = fold("Along the board, to make it narrower", f"""
Woodworkers call this a rip cut. This one is hard with a tenon saw, as [the saw's advice](#cut) says.

{code(LENGTHWAYS)}

{pictures(("lengthways-before", "A saw cutting along a board"), ("lengthways-after", "Two narrower boards"))}

{pick("board", "strip", "wider")}

{cut_table(made["strip"], names)}

The sawn faces are long grain, so they glue well.
""")

    strips = fold("Along a board with a sloping end", f"""
This cuts `sloping`, from the angled example, along its length.

{code(SLOPING_STRIPS)}

{pictures(("strips-before", "A saw cutting along a board with a sloping end"), ("strips-after", "Two strips of different lengths"))}

{pick("sloping", "near", "beyond")}

{cut_table(made["near"], names)}

Both strips keep the sloping end, so they are different lengths. `length` is always along a board's own reference
edge, and for `beyond` that is the sawn one.
""")

    suits = fold("Which cuts suit the saw", f"""
Where a cut goes doesn't depend on the saw, but how practical it is does. Ask the saw:

{code(ADVICE)}

{table(["", "`worst`", "`reason`", "`fix`"], [
    [f"`{name}`", made[name].worst.name, made[name].reason, made[name].fix or "None needed"] for name in ("across", "along", "through")
])}

A tenon saw works this out from two of its sizes, which you can set:

{table(["`TenonSaw`", "Value", "Past it"], [
    ["`max_depth`: blade below the stiff back", show(saw.max_depth), "The cut is refused, because the back won't fit into it"],
    ["`max_along_grain`: half of `blade_length`, unless you set it", show(saw.max_along_grain), "The cut is made, but the advice is that it's hard. This is a rule of thumb"],
])}

Depth is straight in from the face that the saw enters. Cuts across the grain have no greatest distance.
""")

    rank_rows = []
    for title, cut in (
        ("Across, 200 from the start", Cut("top", "start", 200)), ("Along, 40 from the reference edge", Cut("top", "reference_edge", 40)),
        ("Through, to make it 10 thick", Cut("far_edge", "bottom", 10)),
    ):
        order = [f"{one.name} ({advice.worst.name}, {one.convenience[cut.direction]})" for one, advice in rank_saws(made["saws"], made["board"], cut)]
        rank_rows.append([title, *order, *["No other can"] * (2 - len(order))])
    ranking = fold("Which saw is easiest", f"""
When several saws can make a cut, `rank_saws` puts them in order. This is the cut along the board:

{code(RANKING)}

{table(["Cut in the 600 x 90 x 20 board", "First", "Second"], rank_rows)}

A saw that suits the cut comes before one that finds it hard. After that, each saw's `convenience` decides:

{table(["`convenience`", *(f"`{type(one).__name__}`" for one in made["saws"])], [
    [f"`{way}`", *(str(one.convenience[way]) for one in made["saws"])] for way in ("across", "along", "through")
])}

3 is what the saw is made for, 2 is what it does well, and 1 is what another saw would do more easily. These are rules
of thumb. A `Project` can be given a list of saws, and uses the first one for each cut. Instructions can't explain a
band saw yet.
""")

    held_rows = []
    for title, name in (
        ("Across the board", "piece"), ("At an angle", "sloping"), ("From the other end", "tail"),
        ("Along the board", "strip"), ("Along a sloping board", "near"),
    ):
        one = hold_for(made, made[name])
        spots = ", ".join(f"({spot.point[0].item():.0f}, {spot.point[1].item():.0f})" for spot in one.spots)
        held_rows.append([title, one.bench.name.capitalize(), f"{len(one.clamps)} {one.clamps[0].name}s", spots])
    held = fold("How the wood is held", f"""
The wood must be held in two places, or it can turn. Both must be on the same side of the line and clear of the saw.
WoodTorch looks for places that a real clamp can reach, using the sizes of your own tools:

{code(HOLDING_WOOD)}

{table(["Cut", "Bench", "Held by", "Clamps at x, y"], held_rows)}

- A table needs two clamps. A folding workbench's jaws count as both places if two pegs grip the wood.
- The longer side of a cut across a board must be at least 85 mm for two F-clamps, or 189 mm for two pegs.
- Jaws can't hold wood for a cut along a board, because the saw would run between them and into the bench.

A `Project` refuses a cut that nothing can hold the wood for. If other tools could, `missing_tools` says which.
""")

    limits = fold("What cuts can't do yet", f"""
- Stop part of the way through, as a half-lap needs.
- Make a board thinner with a hand saw. {nowhere_to_hold(Cut("start", "bottom", 10))}. A band saw can do it, but
  has no instructions yet.
- Tilt the blade, for a sloping edge.
- Go in a `Project`, unless they are across the board and measured from its start. There are no instructions for the
  others yet, so a project refuses them.
""")

    placing = fold("Place the rail and leg", f"""
{code(PLACE)}

{pictures(("placed", "A leg resting across the end of a rail"))}

{placed}

`contacts` finds the faces that touch, here {pairs}: the leg's first, then the rail's. Faces are
named on the board itself, so they keep their names when it is turned.
""")

    gluing = fold("Glue the leg to the rail", f"""
{code(GLUING)}

{pictures(("glue-before", "Glue spread where the boards will touch"), ("glue-after", "The leg pressed onto the rail"))}

{joint_table(made["glued"], ": none")}

**Doesn't record:** how much glue, or the clamps. A `Project` chooses the clamps and refuses glue where
none can reach.
""")

    screwing = fold("Screw the leg to the rail", f"""
{code(SCREWING)}

{pictures(("screw-before", "A screw above the leg and rail"), ("screw-after", "The joint cut open to show the screw inside"))}

{joint_table(made["screwed"], ": x, y, z, length, diameter")}

The point is where the screw crosses from one board into the other, not where its head is. The second
picture is cut open there: {show(made["leg"].board.thickness)} mm of the screw is in the leg, and the other {show(made["screwed"].params[3] - made["leg"].board.thickness)} mm holds the rail.

**Doesn't record:** the hole. Both boards keep their original shape, and the pilot hole is only in the
instructions.
""")

    corner = fold("The project that these steps come from", f"""
This makes the same corner as above:

{code(HELPING)}
""")
    steps = "\n\n".join(
        fold(name, f"{pictures((f'helper-{name.lower()}', action.caption.split('. ')[0]))}\n\n"
                   f"> {action.caption}\n\n**Worked out from:** {HELPERS[name]}")
        for name, action in helping.items()
    )

    return f"""# Primitive operations

<!-- Made by scripts/make_operations_sheet.py. Change that, not this. -->

Everything that WoodTorch can do to wood today, with the data before and after. All sizes are in
millimetres and angles in degrees. Every number is a PyTorch tensor, shown here as a plain number.

| Operation | Takes | Gives | Changes the wood? |
| --- | --- | --- | --- |
| [Cut](#cut) | 1 `Board` and where to cut it | 2 new `Board`s | Yes |
| [Glue](#glue) | 2 `PlacedBoard`s and a face of each | 1 `Joint` | No |
| [Screw](#screw) | 2 `PlacedBoard`s, a face of each and a point | 1 `Joint` | No |

Operations never change what they are given. Choose any line with an arrow to open it.

[Pencil marks and other helping steps](#pencil-marks-and-other-helping-steps), such as clamping and
drilling, aren't operations. They are worked out from these three.

## The board

Every operation starts from a `Board`. Its shape is five numbers: `length`, `width`, `thickness`,
`start_angle` and `end_angle`. The corners and the six faces are worked out from them.

{the_board}

## Cut

Saw straight through a board, across it or along it. Every cut here is shown on a bench, held as WoodTorch works out.

{describing}

{across}

{angled}

{from_end}

{lengthways}

{strips}

{suits}

{ranking}

{held}

{limits}

## Placing boards

Joining needs to know where boards are, so each is first given a place in 3D. This isn't work on the
wood. It makes the `rail` and `leg` used below.

{placing}

## Glue

Glue two touching faces together.

{gluing}

## Screw

Drive a screw through the first board and into the second, square to the faces.

{screwing}

## Pencil marks and other helping steps

A woodworker also has to mark, clamp and drill. WoodTorch adds these steps when it writes the instructions,
so there is nothing for you to call and they don't change a board.

These are real pictures and words from the instructions. **A** is the leg and **B** is the rail. Marks are drawn
in red because red means "do this now", but yours will be in pencil.

{corner}

{steps}
"""


# Pictures


def cut_scenes(made: dict, name: str, piece: str, offcut: str) -> dict[str, Scene]:
    """A cut being made, then its two pieces moved apart. The board must have a square start."""
    names, (piece, offcut) = (piece, offcut), (made[piece], made[offcut])
    cut = piece.made_by
    board, measured_from = cut.inputs[0], cut.faces[1]
    at, angle, kerf = (p.item() for p in cut.params)
    size = vector(board.length.item(), board.width.item(), board.thickness.item())
    axis = {"start": 0, "end": 0, "reference_edge": 1, "far_edge": 1}[measured_from]
    backwards = measured_from in ("end", "far_edge")
    ahead = torch.eye(3, dtype=torch.float64)[axis]
    # Where the board nearest the origin stops, and the other one starts.
    first, second = (offcut, piece) if backwards else (piece, offcut)
    stop = [first.length, first.width][axis].item()
    restart = size[axis].item() - [second.length, second.width][axis].item()

    middle, along = size / 2, vector(1, 0, 0)
    if axis == 0:
        far = first.far_length.item()
        along = vector(far - stop, size[1].item(), 0)
        along = along / along.norm()
        middle[0] = (stop + far) / 2 + kerf / 2
        middle[2] *= 0.9
    else:
        middle[1] = (stop + restart) / 2
    saw = tool_item(made["saw"], middle, axes(along, torch.linalg.cross(UP, along), UP) @ _tip(8))
    hold = hold_for(made, piece)

    gap = 70
    pieces = {first: PlacedBoard(first), second: PlacedBoard(second, (restart + gap) * ahead)}
    # Sizes are written where the saw doesn't hide them: along the front, or beside the start.
    side, edge = (FRONT, vector(-1, 0, 0))[axis], vector(0, 0, size[2].item())
    room = [edge + 130 * side] if axis else []

    def measure(low: float, long: float, text: str) -> Measure:
        return Measure(edge + low * ahead, edge + (low + long) * ahead, side, text, 44 if axis else 26)

    whole = PlacedBoard(board)
    after = [measure(0, stop, show(vector(stop)[0])), measure(restart + gap, size[axis].item() - restart, show(size[axis] - restart))]
    if angle != 90:
        after.append(Measure(vector(0, *size[1:].tolist()), vector(far, *size[1:].tolist()), -FRONT, show(piece.far_length), 22))
    if axis and board.end_angle != 90:
        for part, placed in pieces.items():
            low = placed.position + edge
            after.append(Measure(low, low + vector(part.length.item(), 0, 0), FRONT, show(part.length), 26))
    for part, word in zip((piece, offcut), names):
        middle_of_top = pieces[part].faces["top"].corners.mean(0)
        if axis == 0:
            middle_of_top[0] = pieces[part].position[0] + (part.length.item() / 2 if part is first else 125)
        after.append(Words(middle_of_top, word))
    if backwards:
        # The handle is in front of the far part of the board, so measure along the back.
        edge, side = edge + vector(0, size[1].item(), 0), -FRONT
    line = measure(size[axis].item() - at if backwards else 0, at, f"at = {at:g}")
    clamps = [spot.point + vector(0, 0, z) for spot in hold.spots for z in (-90, 150)]
    return {
        f"{name}-before": Scene([*hold_items(hold, size[1].item()), wood(whole.corners), saw], [line], [whole.corners, saw.mesh.points, *clamps, *room]),
        f"{name}-after": Scene([wood(pieces[part].corners, bright=part is piece) for part in (first, second)], after, [*(placed.corners for placed in pieces.values()), *room, *(spot + (restart + gap) * ahead for spot in room)]),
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
        **cut_scenes(made, "from-end", "tail", "body"),
        **cut_scenes(made, "lengthways", "strip", "wider"),
        **cut_scenes(made, "strips", "near", "beyond"),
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
