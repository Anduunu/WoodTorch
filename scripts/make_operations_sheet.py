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
from woodtorch import BandSaw, Board, PlacedBoard, Project, rank_saws, rotation
from woodtorch.clamping import shared_area
from woodtorch.connections import Joint
from woodtorch.cuts import Cut, cut_depth
from woodtorch.guides import GLUE, Action, axes, board_item, hold_items, lean, make_cards, tool_item, wood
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

BAND_SAW = """
from woodtorch import BandSaw

band_saw = BandSaw(kerf=1)
narrow, wide = band_saw.cut(board, Cut(into="top", measured_from="reference_edge", at=40))
"""

THINNER = """
lower, upper = band_saw.cut(board, Cut(into="far_edge", measured_from="bottom", at=10))
"""

RANKING = """
from woodtorch import rank_saws

saws = [saw, band_saw]
ranked = rank_saws(saws, board, Cut(into="top", measured_from="reference_edge", at=40))
easiest, advice = ranked[0]
"""

HOLDING_WOOD = """
from woodtorch import FoldingWorkbench, Table, Toolbox
from woodtorch.holding import first_hold

toolbox = Toolbox(bench=Table(), other_benches=(FoldingWorkbench(),))
hold = first_hold(board, Cut(into="top", measured_from="start", at=350), toolbox)
"""

LAPPING = """
from woodtorch import Board, Lap, cut_lap

square = Board(length=300, width=40, thickness=40, wood="pine")
lapped = cut_lap(square, Lap(end="start", into="top", length=40, depth=20))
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

HALF_LAP = """
lap_rail = PlacedBoard(lapped)
lap_leg = PlacedBoard(
    cut_lap(square, Lap(end="start", into="bottom", length=40, depth=20)),
    position=(40, 0, 0),
    rotation=rotation("z", 90),
)
"""

GLUING_LAP = """
from woodtorch import combine_glue

glued_faces = Glue().join_all(lap_leg, lap_rail)
glue_advice = combine_glue([joint.advice for joint in glued_faces])
"""

SCREWING_LAP = """
from woodtorch import combine_glue_and_screws

lap_screw = Screw(length=35, diameter=4).join(
    lap_leg, "cheek_at_start", lap_rail, "cheek_at_start", at=(20, 20, 20)
)
advice = combine_glue_and_screws(glue_advice, [lap_screw.advice])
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
    for snippet in (CUT, ANGLED, FROM_END, LENGTHWAYS, SLOPING_STRIPS, BAND_SAW, THINNER, ADVICE, RANKING, HOLDING_WOOD, LAPPING, PLACE, GLUING, SCREWING, HALF_LAP, GLUING_LAP, SCREWING_LAP, HELPING):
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
    if any(b.laps for b in boards.values()):
        laps = lambda b: ", ".join(f'`Lap("{one.end}", "{one.into}", {show(one.length)}, {show(one.depth)})`' for one in b.laps)
        rows.append(["`laps`", *(laps(b) or "none" for b in boards.values())])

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


def joint_table(joint: Joint, params: str, parts: str = "(`leg`, `rail`)") -> str:
    return table(["`Joint`", "Value"], [
        ["`kind`", f'`"{joint.kind}"`'],
        ["`parts`", parts],
        ["`faces`", f"`{joint.faces}`"],
        [f"`params`{params}", f"`{show(joint.params)}`"],
        ["`advice.rating`", joint.advice.worst.name],
        ["`advice.reason`", joint.advice.reason],
    ])


def write_sheet(made: dict) -> str:
    cuts = ("board", "piece", "offcut", "sloping", "rest", "tail", "body", "strip", "wider", "near", "beyond", "narrow", "wide", "lower", "upper", "square", "lapped")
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

    band = fold("Along the board, with a band saw", f"""
A band saw is a machine, so the wood moves and the blade stays where it is. Nothing is clamped. The side that you
measure from slides along the fence, which is locked {show(made["narrow"].width)} mm from the blade, and the table holds the wood up.

{code(BAND_SAW)}

{pictures(("band-saw-before", "A board pushed along a band saw's fence"), ("band-saw-after", "Two narrower boards"))}

{pick("board", "narrow", "wide")}

{cut_table(made["narrow"], names)}

This is the same cut as with the tenon saw, but the band saw's kerf is wider, so `wide` is a little smaller. The fence
goes up to {made["band_saw"].fence_reach:g} mm from the blade, and wood up to {made["band_saw"].max_thickness:g} mm thick fits under the guides.

**Staying safe:** {made["band_saw"].safety}

**Can't do yet:** appear in a project's instructions, because they can't explain a band saw.
""")

    thinner = fold("Through the thickness, with a band saw", f"""
Woodworkers call this resawing. The board stands on its edge, with its bottom against the fence.

{code(THINNER)}

{pictures(("thinner-before", "A board standing on its edge against a band saw's fence"), ("thinner-after", "Two thinner boards"))}

{pick("board", "lower", "upper")}

{cut_table(made["lower"], names)}

A tenon saw can't do this, because its stiff back stops it and nothing would be left to hold.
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
- Stop part of the way through, except to cut a block from the end of a board. See [Lap](#lap).
- Go through a board that has a lap in it. Cut it to size first, then cut its laps.
- Make a board thinner with a hand saw. {nowhere_to_hold(Cut("start", "bottom", 10))}. A band saw can do it, but
  has no instructions yet.
- Tilt the blade, for a sloping edge.
- Go in a `Project`, unless they are across the board and measured from its start. There are no instructions for the
  others yet, so a project refuses them.
""")

    lapping = fold("Cut a lap in the end of a board", f"""
A `Lap` is a block missing from the end of a board, which makes it L-shaped. Two boards with laps that match fit
together flush, as a half-lap joint.

{code(LAPPING)}

{pictures(("lap-before", "A board with a block marked at its start"), ("lap-after", "The L-shaped board, with its new faces named"))}

{pick("square", "lapped")}

{table(["`Operation`", "Value"], [
    ["`kind`", '`"lap"`'], ["`inputs`", "(`square`,)"], ["`faces`: end, into", f"`{made['lapped'].made_by.faces}`"],
    ["`params`: length, depth", f"`{show(made['lapped'].made_by.params)}`"],
])}

- **The sizes stay those of the whole board.** `laps` says what is missing, and `volume` leaves it out:
  {show(made["square"].volume)} mm³ becomes {show(made["lapped"].volume)} mm³.
- **New faces:** the cheek is the wide one and the shoulder is the step. The two faces beside the lap are now
  L-shaped, so each is in two parts, such as `reference_edge` and `reference_edge_at_start`.
- **Kerf:** it comes out of the block, which is all waste, so what is left is exactly the size you asked for.
- A lap can go into the top, the bottom or either edge, and each end of a board can have one.

**This says what is cut, not how.** There are several ways, and all of them end with a chisel.
[half-laps.md](half-laps.md) lists them in order, with what each needs and where that came from.

**Can't do yet:** laps in the middle of a board or in a sloping end, or go in a `Project`, because there are no
instructions for cutting one.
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

    glued_rows = [
        [f"`{one.faces[0]}`", f"`{one.faces[1]}`", one.advice.worst.name, one.advice.reason] for one in made["glued_faces"]
    ]
    gluing_lap = fold("Glue a half-lap, where several faces touch", f"""
These are two L-shaped boards, both cut from `square` in [Lap](#lap). The leg's lap goes into its bottom, so it drops
onto the rail's:

{code(HALF_LAP)}

`join_all` finds every pair of faces that touch and glues them all. `combine_glue` then judges them together:

{code(GLUING_LAP)}

{pictures(("lap-glue-before", "Glue on the rail's cheek and shoulder, with the leg above"), ("lap-glue-after", "The two L-shaped boards together, flush on top"))}

The leg's own shoulder is glued too, but its lap hides most of it here. There is a `Joint` for each pair, best first:

{table(["Leg's face", "Rail's face", "`advice.rating`", "`advice.reason`"], glued_rows)}

| `glue_advice` | Value |
| --- | --- |
| `rating` | {made["glue_advice"].worst.name} |
| `reason` | {made["glue_advice"].reason} |

The best pair decides, because that is what holds the joint. The shoulders are end grain against long grain, so they
are weak, but they don't make the cheeks any worse.

**Doesn't consider:** how big each pair of faces is, or whether a clamp can reach.
""")

    screwing_lap = fold("Screw a half-lap as well", f"""
This uses the same two boards as the glued half-lap above. The screw goes through the cheeks:

{code(SCREWING_LAP)}

{pictures(("lap-screw-before", "A screw above the half-lap"), ("lap-screw-after", "The half-lap cut open to show the screw in both halves"))}

{joint_table(made["lap_screw"], ": x, y, z, length, diameter", "(`lap_leg`, `lap_rail`)")}

Each board is only 20 mm thick at its lap, and WoodTorch measures that, not the whole 40 mm. A longer screw would come
out of the other side, so a screw alone is always weak in a half-lap with equal halves. With the glue as well:

| `advice` | Value |
| --- | --- |
| `rating` | {made["advice"].worst.name} |
| `reason` | {made["advice"].reason} |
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
| [Lap](#lap) | 1 `Board` and the block to remove | 1 new `Board`, which is L-shaped | Yes |
| [Glue](#glue) | 2 `PlacedBoard`s, and a face of each or every face that touches | 1 `Joint` for each pair of faces | No |
| [Screw](#screw) | 2 `PlacedBoard`s, a face of each and a point | 1 `Joint` | No |

Operations never change what they are given. Choose any line with an arrow to open it.

[Pencil marks and other helping steps](#pencil-marks-and-other-helping-steps), such as clamping and
drilling, aren't operations. They are worked out from cuts, glue and screws.

## The board

Every operation starts from a `Board`. Its shape is five numbers: `length`, `width`, `thickness`,
`start_angle` and `end_angle`. The corners and the six faces are worked out from them. A board with
[laps](#lap) has those too.

{the_board}

## Cut

Saw straight through a board, across it or along it. Every cut here can really be made. Those with a hand saw are
shown on a bench, held as WoodTorch works out, and those with a band saw are against its fence.

{describing}

{across}

{angled}

{from_end}

{lengthways}

{strips}

{band}

{thinner}

{suits}

{ranking}

{held}

{limits}

## Lap

Cut a block out of the end of a board, so that it is L-shaped.

{lapping}

## Placing boards

Joining needs to know where boards are, so each is first given a place in 3D. This isn't work on the
wood. It makes the `rail` and `leg` used below.

{placing}

## Glue

Glue two touching faces together, or every pair that touches.

{gluing}

{gluing_lap}

## Screw

Drive a screw through the first board and into the second, square to the faces.

{screwing}

{screwing_lap}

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
    by_hand = made[piece].made_by.params[2] == made["saw"].kerf
    before = held_on_a_bench(made, made[piece]) if by_hand else against_a_fence(made["band_saw"], made[piece])
    return {f"{name}-before": before, f"{name}-after": moved_apart((piece, offcut), made[piece], made[offcut])}


def held_on_a_bench(made: dict, piece: Board) -> Scene:
    """A hand saw cutting across or along a board."""
    cut = piece.made_by
    board, measured_from = cut.inputs[0], cut.faces[1]
    at, angle, kerf = (p.item() for p in cut.params)
    length, width, thick = (size.item() for size in (board.length, board.width, board.thickness))
    across, backwards = measured_from in ("start", "end"), measured_from in ("end", "far_edge")
    line = (length if across else width) - at if backwards else at
    middle = line + (-kerf if backwards else kerf) / 2
    if across:
        slope = width / torch.tan(torch.deg2rad(vector(angle)[0])).item()
        along = vector(slope, width, 0)
        middle, along = vector(middle + slope / 2, width / 2, thick * 0.45), along / along.norm()
    else:
        middle, along = vector(length / 2, middle, thick / 2), vector(1, 0, 0)
    saw = tool_item(made["saw"], middle, axes(along, torch.linalg.cross(UP, along), UP) @ _tip(8))
    hold, whole = hold_for(made, piece), PlacedBoard(board)

    # Sizes are written where the saw doesn't hide them: along the front, or beside the start. The handle is in front
    # of the far part of the board, so from there they are along the back.
    ahead, side = (vector(1, 0, 0), FRONT) if across else (vector(0, 1, 0), vector(-1, 0, 0))
    edge = vector(0, 0, thick)
    room = [] if across else [edge + 130 * side]
    if backwards and across:
        edge, side = edge + vector(0, width, 0), -FRONT
    low = line if backwards else 0
    size = Measure(edge + low * ahead, edge + (low + at) * ahead, side, f"at = {at:g}", 26 if across else 44)
    clamps = [spot.point + vector(0, 0, z) for spot in hold.spots for z in (-90, 150)]
    return Scene([*hold_items(hold, width), wood(whole.corners), saw], [size], [whole.corners, saw.mesh.points, *clamps, *room])


def against_a_fence(saw: BandSaw, piece: Board) -> Scene:
    """A band saw cutting along or through a board, seen from its open side. The wood is pushed to the right."""
    cut = piece.made_by
    board, (into, measured_from) = cut.inputs[0], cut.faces
    at, _, kerf = (p.item() for p in cut.params)
    height = cut_depth(board, Cut(into, measured_from, at)).item()
    seen = rotation("z", -90)
    # The model's fence is 100 mm from the teeth, and its guides are 70 mm above the table.
    lift = vector(0, 0, height + 8 - 70)
    machine = tool_item(saw, vector(0, 0, 0), seen, slide={"fence": vector(100 - at - kerf / 2, 0, 0), "guide": lift, "guard": lift})

    # The side measured from faces the fence, and the saw goes in through whichever face is on top.
    ways = {"reference_edge": (1, 1), "far_edge": (1, -1), "bottom": (2, 1), "top": (2, -1)}
    turn = torch.zeros(3, 3, dtype=torch.float64)
    (away, sign), (up, over) = ways[measured_from], ways[into]
    turn[:, away], turn[:, up] = sign * vector(1, 0, 0), -over * UP
    turn[:, 0] = torch.linalg.cross(turn[:, 1], turn[:, 2])
    corners = PlacedBoard(board, rotation=turn).corners
    # 150 mm of it has gone past the blade.
    corners = corners + vector(-at - kerf / 2, 150, 0) - vector(corners[:, 0].min().item(), corners[:, 1].max().item(), corners[:, 2].min().item())
    trailing = vector(0, corners[:, 1].min().item(), height)
    size = Measure(
        seen @ (trailing + vector(-at - kerf / 2, 0, 0)), seen @ (trailing + vector(-kerf / 2, 0, 0)), vector(-1, 0, 0), f"at = {at:g}", 44,
    )
    corners = corners @ seen.mT
    room = [vector(x, y, z) for x in (-200, 200) for y in (-228, 100) for z in (-40, height + 120)]
    return Scene([machine, wood(corners)], [size], [corners, *room, size.start + vector(-130, 0, 0)])


def moved_apart(names: tuple[str, str], piece: Board, offcut: Board) -> Scene:
    """The two pieces of a cut, with their sizes."""
    cut = piece.made_by
    board, measured_from = cut.inputs[0], cut.faces[1]
    size = vector(board.length.item(), board.width.item(), board.thickness.item())
    axis = {"start": 0, "end": 0, "reference_edge": 1, "far_edge": 1, "bottom": 2, "top": 2}[measured_from]
    ahead, gap = torch.eye(3, dtype=torch.float64)[axis], 70
    # The board nearest the origin, and the other one.
    first, second = (offcut, piece) if measured_from in ("end", "far_edge", "top") else (piece, offcut)
    stop, rest = ([part.length, part.width, part.thickness][axis].item() for part in (first, second))
    apart = (size[axis].item() - rest + gap) * ahead
    pieces = {first: PlacedBoard(first), second: PlacedBoard(second, apart)}

    # Sizes are along the front, beside the start or beside the end.
    side = (FRONT, vector(-1, 0, 0), vector(1, 0, 0))[axis]
    edge = (vector(0, 0, size[2].item()), vector(0, 0, size[2].item()), vector(size[0].item(), 0, 0))[axis]
    notes = [
        Measure(edge + low, edge + low + long * ahead, side, show(vector(long)[0]), 44 if axis else 26)
        for low, long in ((0 * ahead, stop), (apart, rest))
    ]
    angle = cut.params[1].item()
    if angle != 90:
        back = vector(0, *size[1:].tolist())
        notes.append(Measure(back, back + vector(first.far_length.item(), 0, 0), -FRONT, show(first.far_length), 22))
    if axis == 1 and board.end_angle != 90:
        for part, placed in pieces.items():
            low = placed.position + edge
            notes.append(Measure(low, low + vector(part.length.item(), 0, 0), FRONT, show(part.length), 26))
    for part, word in zip((piece, offcut), names):
        middle = pieces[part].faces["top"].corners.mean(0)
        if axis == 0:
            middle[0] = pieces[part].position[0] + (part.length.item() / 2 if part is first else 125)
        notes.append(Words(middle, word))
    room = [spot for low in (0 * ahead, apart) for spot in [edge + low + 130 * side]] if axis else []
    return Scene([wood(pieces[part].corners, bright=part is piece) for part in (first, second)], notes, [*(placed.corners for placed in pieces.values()), *room])


def glue_on(part: PlacedBoard, face: str) -> Item:
    """A zigzag of glue on a face, whichever way it points."""
    corners = part.faces[face].corners
    across, up = corners[1] - corners[0], corners[3] - corners[0]
    wide, high = across.norm().item(), up.norm().item()
    line = _wavy_line(torch.stack([vector(x, y, 0) for x, y in ((0, 0), (wide, 0), (wide, high), (0, high))]))
    bead = join([strip(p, q, 3, 2, GLUE) for p, q in zip(line, line[1:])])
    bead = replace(bead, faces=torch.zeros_like(bead.faces), bodies=torch.zeros_like(bead.faces))
    return Item(bead.moved(corners[0], torch.stack((across / wide, up / high, part.faces[face].normal), -1)), look="colour")


def lap_scenes(made: dict) -> dict[str, Scene]:
    """An L-shaped board, then two of them glued and screwed together."""
    lapped, leg, rail = PlacedBoard(made["lapped"]), made["lap_leg"], made["lap_rail"]
    (lap,) = made["lapped"].laps
    length, depth = lap.length.item(), lap.depth.item()
    wide, thick = lapped.board.width.item(), lapped.board.thickness.item()
    block = PlacedBoard(Board(length, lapped.board.width, depth, "pine"), (0, 0, thick - depth))
    left = vector(-1, 0, 0)
    middle = {name: face.corners.mean(0) for name, face in lapped.faces.items()}
    named = [Words(middle[name] + away, name, middle[name]) for name, away in (
        ("cheek_at_start", vector(-30, 30, 90)), ("shoulder_at_start", vector(60, 30, 75)),
        ("reference_edge_at_start", vector(-10, -40, -40)), ("reference_edge", vector(30, -40, -50)),
    )]
    raised = leg.moved((0, 0, 70))
    near = [vector(a, b, c) for a in (0, 130) for b in (0, 130) for c in (0, 60)]
    joined = [board_item(rail), board_item(leg, bright=False)]
    x, y, z, size, diameter = (p.item() for p in made["lap_screw"].params)
    screw, head = screw_mesh(size, diameter), thick

    def opened(part: PlacedBoard, bright: bool) -> Item:
        """The part with everything in front of the screw taken away."""
        item = board_item(part, bright=bright)
        corners = item.mesh.triangles.clone()
        corners[..., 1] = corners[..., 1].clamp(min=y)
        return replace(item, mesh=replace(item.mesh, triangles=corners))

    return {
        "lap-before": Scene([board_item(lapped), wood(block.corners, bright=False)], [
            Measure(vector(0, wide, thick), vector(length, wide, thick), -FRONT, f"length = {length:g}", 45),
            Measure(vector(0, 0, thick - depth), vector(0, 0, thick), left, f"depth = {depth:g}", 75),
        ], [lapped.corners, vector(-130, 0, 20), vector(20, 110, 40)]),
        "lap-after": Scene([board_item(lapped)], named, [lapped.corners]),
        "lap-glue-before": Scene(
            [board_item(rail), board_item(raised, bright=False), glue_on(rail, "cheek_at_start"), glue_on(rail, "shoulder_at_start"), glue_on(raised, "shoulder_at_start")],
            [Arrow(vector(20, 160, 65), vector(20, 160, 5))], [vector(*p) for p in ((0, 0, 0), (170, 0, 0), (0, 170, 110), (-20, 0, 60))],
        ),
        "lap-glue-after": Scene(joined, [Words(vector(150, 20, 40), "lap_rail"), Words(vector(20, 150, 40), "lap_leg")], [*near, vector(200, 0, 0), vector(0, 200, 0)]),
        "lap-screw-before": Scene([*joined, Item(screw.moved(vector(x, y, head + 25)))], [Mark(vector(x, y, head))], [*near, vector(x, y, head + 25 + size)]),
        "lap-screw-after": Scene([opened(rail, True), opened(leg, False), Item(screw.moved(vector(x, y, head - size)))], [
            Mark(vector(x, y, z)),
            Measure(vector(0, y, z), vector(0, y, head), left, show(vector(head - z)[0]), 26),
            Measure(vector(0, y, head - size), vector(0, y, z), left, show(vector(size - head + z)[0]), 26),
        ], [vector(a, y, c) for a in (-25, 110) for c in (0, 50)]),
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
        **cut_scenes(made, "band-saw", "narrow", "wide"),
        **cut_scenes(made, "thinner", "lower", "upper"),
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
        **lap_scenes(made),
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
