# Gradients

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

```python
import torch
from woodtorch import Board, TenonSaw

kerf = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
board = Board(length=600, width=90, thickness=20, wood="pine")
piece, offcut = TenonSaw(kerf).cut(board, at=350)

offcut.length.backward()
answer = kerf.grad
```

`answer` is -1: each extra millimetre of kerf makes the offcut a millimetre shorter.

## Cut

Read across for what a result depends on. An empty space means no effect. Lengths are in mm, volumes in
mm³ and angles in degrees. These are for the 600 x 90 x 20 board, cut at 350 with a 0.5 kerf.

**Square, `angle=90`**

| Result | `board.length` | `board.width` | `board.thickness` | `at` | `angle` | `kerf` |
| --- | --- | --- | --- | --- | --- | --- |
| `piece.length` |  |  |  | 1 |  |  |
| `piece.far_length` |  |  |  | 1 | -1.571 |  |
| `piece.volume` |  | 7000 | 31500 | 1800 | -1413.72 |  |
| `offcut.length` | 1 |  |  | -1 |  | -1 |
| `offcut.far_length` | 1 |  |  | -1 | 1.571 | -1 |
| `offcut.volume` | 1800 | 4990 | 22455 | -1800 | 1413.72 | -1800 |

**Sloping, `angle=120`**

| Result | `board.length` | `board.width` | `board.thickness` | `at` | `angle` | `kerf` |
| --- | --- | --- | --- | --- | --- | --- |
| `piece.length` |  |  |  | 1 |  |  |
| `piece.far_length` |  | -0.577 |  | 1 | -2.094 |  |
| `piece.volume` |  | 5960.77 | 29161.7 | 1800 | -1884.96 |  |
| `offcut.length` | 1 |  |  | -1 | -0.006 | -1.155 |
| `offcut.far_length` | 1 | 0.577 |  | -1 | 2.089 | -1.155 |
| `offcut.volume` | 1800 | 6027.68 | 24786.3 | -1800 | 1874.48 | -2078.46 |

**The same as formulas**, for a board with a square start and end. `k` is π / 180, because angles are in degrees.

| Raise | `piece.length` | `piece.far_length` | `offcut.length` |
| --- | --- | --- | --- |
| `at` | 1 | 1 | -1 |
| `angle` | 0 | -k · width / sin²(angle) | k · kerf · cos(angle) / sin²(angle) |
| `board.width` | 0 | 1 / tan(angle) | 0 |
| `kerf` | 0 | 0 | -1 / sin(angle) |

The arrows show which way each corner of the piece moves, drawn much longer than life. Raising `at` moves
the whole cut. Raising `angle` moves only the far corner, because the near one stays at the mark.

<img src="gradients/raise-at.svg" alt="Both cut corners move along the board" width="49%">
<img src="gradients/raise-angle.svg" alt="Only the far cut corner moves" width="49%">

**Along the board,** 40 from the reference edge

| Result | `board.length` | `board.width` | `board.thickness` | `at` | `kerf` |
| --- | --- | --- | --- | --- | --- |
| `strip.width` |  |  |  | 1 |  |
| `strip.volume` | 800 |  | 24000 | 12000 |  |
| `wider.width` |  | 1 |  | -1 | -1 |
| `wider.volume` | 990 | 12000 | 29700 | -12000 | -12000 |

**Through the thickness,** 10 from the bottom of a block 60 long

| Result | `board.length` | `board.width` | `board.thickness` | `at` | `kerf` |
| --- | --- | --- | --- | --- | --- |
| `lower.thickness` |  |  |  | 1 |  |
| `lower.volume` | 900 | 600 |  | 5400 |  |
| `upper.thickness` |  |  | 1 | -1 | -1 |
| `upper.volume` | 855 | 570 | 5400 | -5400 | -5400 |

Neither of these changes `length` here, because the ends are square. If an end slopes, a cut along the board
also changes the length of one of its pieces.

## Place

Moving a board by 1 mm moves every corner by 1 mm. Turning it moves each corner in proportion to how far it
is from the board's own origin. Here the leg is turned by a degree, so its far end moves about
5.28 mm.

<img src="gradients/turn-leg.svg" alt="The far end of the leg moves most when it is turned" width="49%">

## Clash check

This isn't an operation, but it is the most useful gradient for moving boards. The leg here starts 5 mm
inside the rail.

```python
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
```

`clash.depth` is 5, and `lift` is -1: each millimetre that the leg goes up takes a millimetre off
the clash. Boards that don't clash aren't listed, so then there is nothing to call `backward()` on.

## Glue and screw

```python
from woodtorch import Glue, Screw

x = torch.tensor(20.0, dtype=torch.float64, requires_grad=True)
leg = PlacedBoard(leg.board, (40, 0, 40), rotation("z", 90))
glued = Glue().join(leg, "bottom", rail, "top")
screwed = Screw(length=50, diameter=4).join(leg, "bottom", rail, "top", at=(x, 20, 40))
```

| Result | Value | Has a gradient? |
| --- | --- | --- |
| `glued.params` | `()` | Nothing to ask about |
| `glued.advice.rating` | GOOD | No |
| `screwed.params[0]`, which is `x` | 20 | Yes |
| `screwed.advice.rating` | GOOD | No |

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
