"""Make the cheat sheet of gradients: docs/gradients.md and its pictures.

Run this after changing an operation, or adding one:

    python scripts/make_gradients_sheet.py

It goes with docs/operations.md, and uses the same boards. Every number is worked out by
PyTorch from the real operations.
"""

import torch
from make_operations_sheet import DOCS, UP, Words, show, standalone, table
from torch import Tensor
from torch.autograd.functional import jacobian

from woodtorch import Board, Cut, PlacedBoard, TenonSaw, rotation
from woodtorch.guides import wood
from woodtorch.mesh import vector
from woodtorch.render import Arrow, Scene

ASK = """
import torch
from woodtorch import Board, TenonSaw

kerf = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
board = Board(length=600, width=90, thickness=20, wood="pine")
piece, offcut = TenonSaw(kerf).cut(board, at=350)

offcut.length.backward()
answer = kerf.grad
"""

CLASH = """
from woodtorch import PlacedBoard, clashes, rotation

height = torch.tensor(35.0, dtype=torch.float64, requires_grad=True)
rail = PlacedBoard(Board(length=300, width=40, thickness=40, wood="pine"))
leg = PlacedBoard(
    Board(length=300, width=40, thickness=20, wood="pine"),
    position=(40, 0, height),
    rotation=rotation("z", 90),
)
(clash,) = clashes({"leg": leg, "rail": rail})
clash.depth.backward()
lift = height.grad
"""

JOINING = """
from woodtorch import Glue, Screw

x = torch.tensor(20.0, dtype=torch.float64, requires_grad=True)
leg = PlacedBoard(leg.board, (40, 0, 40), rotation("z", 90))
glued = Glue().join(leg, "bottom", rail, "top")
screwed = Screw(length=50, diameter=4).join(leg, "bottom", rail, "top", at=(x, 20, 40))
"""

INPUTS = ("board.length", "board.width", "board.thickness", "at", "angle", "kerf")
RESULTS = ("piece.length", "piece.far_length", "piece.volume", "offcut.length", "offcut.far_length", "offcut.volume")


def numbers(*values: float) -> tuple[Tensor, ...]:
    return tuple(torch.tensor(float(value), dtype=torch.float64) for value in values)


def cut(length, width, thickness, at, angle, kerf) -> tuple[Tensor, ...]:
    pieces = TenonSaw(kerf).cut(Board(length, width, thickness, "pine"), at, angle)
    return tuple(value for one in pieces for value in (one.length, one.far_length, one.volume))


def cut_table(angle: float) -> str:
    values = numbers(600, 90, 20, 350, angle, 0.5)
    assert torch.autograd.gradcheck(cut, tuple(value.clone().requires_grad_() for value in values))
    rows = [
        [f"`{name}`", *(show(value) if value.abs() > 1e-9 else "" for value in row)]
        for name, row in zip(RESULTS, jacobian(cut, values))
    ]
    return table(["Result", *(f"`{name}`" for name in INPUTS)], rows)


def lengthways_table(length: float, cut: Cut, size: str, names: tuple[str, str]) -> str:
    """The gradients of a cut that changes the board's width or thickness."""
    def pieces(length, width, thickness, at, kerf) -> tuple[Tensor, ...]:
        both = TenonSaw(kerf).cut(Board(length, width, thickness, "pine"), Cut(cut.into, cut.measured_from, at))
        return tuple(value for one in both for value in (getattr(one, size), one.volume))

    values = numbers(length, 90, 20, cut.at, 0.5)
    assert torch.autograd.gradcheck(pieces, tuple(value.clone().requires_grad_() for value in values))
    results = [f"`{name}.{field}`" for name in names for field in (size, "volume")]
    rows = [
        [result, *(show(value) if value.abs() > 1e-9 else "" for value in row)]
        for result, row in zip(results, jacobian(pieces, values))
    ]
    return table(["Result", *(f"`{name}`" for name in INPUTS if name != "angle")], rows)


def run_snippets() -> dict:
    made: dict = {}
    for snippet in (ASK, CLASH, JOINING):
        exec(snippet, made)
    return made


def write_sheet(made: dict) -> str:
    code = lambda text: f"```python\n{text.strip()}\n```"
    picture = lambda name, alt: f'<img src="gradients/{name}.svg" alt="{alt}" width="49%">'
    rating = {True: "Yes", False: "No"}
    return f"""# Gradients

<!-- Made by scripts/make_gradients_sheet.py. Change that, not this. -->

A gradient says how much a result changes when you raise one number by 1 and leave the rest alone. For
example, a gradient of -2 means that the result goes down by 2. It is true for small changes. PyTorch uses
gradients to improve a design a little at a time.

See [operations.md](operations.md) for what each operation does.

| Operation | Has gradients | Has none |
| --- | --- | --- |
| [Cut](#cut) | Every size, angle and volume of both pieces | `advice.rating`: it only jumps between ratings |
| [Place](#place) | Corners and faces | `contacts`: faces either touch or they don't |
| [Glue](#glue-and-screw) | | `advice.rating`: it only jumps between ratings |
| [Screw](#glue-and-screw) | `params`, which are the numbers you gave | `advice.rating` |
| [Clash check](#clash-check) | `depth`: how far boards go through each other | Whether a clash is listed |

## Ask for a gradient

Make the number a tensor with `requires_grad=True`, use it as normal, then call `backward()` on one result.

{code(ASK)}

`answer` is {show(made["answer"])}: each extra millimetre of kerf makes the offcut a millimetre shorter.

## Cut

Read across for what a result depends on. An empty space means no effect. Lengths are in mm, volumes in
mm³ and angles in degrees. These are for the 600 x 90 x 20 board, cut at 350 with a 0.5 kerf.

**Square, `angle=90`**

{cut_table(90)}

**Sloping, `angle=120`**

{cut_table(120)}

**The same as formulas**, for a board with a square start and end. `k` is π / 180, because angles are in degrees.

| Raise | `piece.length` | `piece.far_length` | `offcut.length` |
| --- | --- | --- | --- |
| `at` | 1 | 1 | -1 |
| `angle` | 0 | -k · width / sin²(angle) | k · kerf · cos(angle) / sin²(angle) |
| `board.width` | 0 | 1 / tan(angle) | 0 |
| `kerf` | 0 | 0 | -1 / sin(angle) |

The arrows show which way each corner of the piece moves, drawn much longer than life. Raising `at` moves
the whole cut. Raising `angle` moves only the far corner, because the near one stays at the mark.

{picture("raise-at", "Both cut corners move along the board")}
{picture("raise-angle", "Only the far cut corner moves")}

**Along the board,** 40 from the reference edge

{lengthways_table(600, Cut("top", "reference_edge", 40), "width", ("strip", "wider"))}

**Through the thickness,** 10 from the bottom of a block 60 long

{lengthways_table(60, Cut("start", "bottom", 10), "thickness", ("lower", "upper"))}

Neither of these changes `length` here, because the ends are square. If an end slopes, a cut along the board
also changes the length of one of its pieces.

## Place

Moving a board by 1 mm moves every corner by 1 mm. Turning it moves each corner in proportion to how far it
is from the board's own origin. Here the leg is turned by a degree, so its far end moves about
{show(turning()[2].norm().round(decimals=2))} mm.

{picture("turn-leg", "The far end of the leg moves most when it is turned")}

## Clash check

This isn't an operation, but it is the most useful gradient for moving boards. The leg here starts 5 mm
inside the rail.

{code(CLASH)}

`clash.depth` is {show(made["clash"].depth)}, and `lift` is {show(made["lift"])}: each millimetre that the leg goes up takes a millimetre off
the clash. Boards that don't clash aren't listed, so then there is nothing to call `backward()` on.

## Glue and screw

{code(JOINING)}

| Result | Value | Has a gradient? |
| --- | --- | --- |
| `glued.params` | `()` | Nothing to ask about |
| `glued.advice.rating` | {glued(made)} | {rating[made["glued"].advice.rating.requires_grad]} |
| `screwed.params[0]`, which is `x` | {show(made["screwed"].params[0])} | {rating[made["screwed"].params[0].requires_grad]} |
| `screwed.advice.rating` | {made["screwed"].advice.worst.name} | {rating[made["screwed"].advice.rating.requires_grad]} |

So PyTorch can't yet improve a joint. It would need smooth results, such as how deep a screw goes into
the second board or how far it is from an edge. Both are worked out inside `Screw.join`, but aren't given out.

## When gradients mislead

- **Steps:** ratings, `contacts` and errors jump from one answer to another, so they say nothing about small changes.
- **Corners in the maths:** the clash depth is the shortest way out. Where two ways are equally short, the gradient
  suddenly changes, so a check there isn't reliable.
- **Lost gradients:** `.item()`, `float()` and `.detach()` cut the link back to your number. Drawings and instructions
  use them, so nothing after that point has gradients.
- **Units:** an angle's gradient is for one degree and a length's for one millimetre, so don't compare them directly.
- **Volumes are big numbers:** thousands of mm³ for each mm. Scale them before mixing them with lengths.
"""


def glued(made: dict) -> str:
    return made["glued"].advice.worst.name


# Pictures


def moves(corners, value: float) -> Tensor:
    """How far each corner moves when a number goes up by 1."""
    return jacobian(corners, numbers(value)[0])


def turning() -> Tensor:
    """How the leg's corners move when it is turned a degree more."""
    leg = Board(300, 40, 20, "pine")
    return moves(lambda angle: PlacedBoard(leg, (40, 0, 40), rotation("z", angle)).corners, 90)


def arrows(corners: Tensor, change: Tensor, scale: float, unit: str) -> list:
    """An arrow on each top corner that moves. The one that moves most says how far."""
    notes = []
    top, moved = corners[4:], change[4:]
    for corner, move in zip(top, moved):
        if move.norm() > 0.05:
            start = corner + 2 * UP
            notes.append(Arrow(start, start + move * scale))
    most = int(moved.norm(dim=-1).argmax())
    end = top[most] + moved[most] * scale
    return [*notes, Words(end + 70 * UP, f"{show(moved[most].norm().round(decimals=2))} mm {unit}", end + 8 * UP)]


def scenes() -> dict[str, Scene]:
    board = Board(600, 90, 20, "pine")

    def piece(at, angle):
        return PlacedBoard(TenonSaw(0.5).cut(board, at, angle)[0]).corners

    at, angle = numbers(350, 120)
    corners = piece(at, angle)
    leg = PlacedBoard(Board(300, 40, 20, "pine"), (40, 0, 40), rotation("z", 90)).corners
    rail = PlacedBoard(Board(300, 40, 40, "pine")).corners
    room = [corners, vector(470, 0, 20), vector(420, 90, 90)]
    return {
        "raise-at": Scene([wood(corners)], arrows(corners, moves(lambda v: piece(v, angle), 350), 70, "per mm"), room),
        "raise-angle": Scene([wood(corners)], arrows(corners, moves(lambda v: piece(at, v), 120), 45, "per degree"), room),
        "turn-leg": Scene([wood(rail, bright=False), wood(leg)], arrows(leg, turning(), 14, "per degree"), [rail, leg, vector(-150, 300, 150)]),
    }


if __name__ == "__main__":
    (DOCS / "gradients").mkdir(exist_ok=True)
    (DOCS / "gradients.md").write_text(write_sheet(run_snippets()), encoding="utf-8", newline="\n")
    for file, scene in scenes().items():
        svg = standalone(scene.svg(620, 380, file.replace("-", " "), margin=48))
        (DOCS / "gradients" / f"{file}.svg").write_text(svg, encoding="utf-8", newline="\n")
        print(f"Drew {file}")
