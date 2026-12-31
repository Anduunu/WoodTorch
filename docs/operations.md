# Primitive operations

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

<img src="operations/board.svg" alt="A board with its six faces named" width="49%">

`length` is measured along the reference edge. An angle of 90 is square. Less than 90 leans
towards the end as it crosses the board, and more than 90 leans back towards the start.

## Cut

Saw straight through a board, from one long edge to the other.

```python
from woodtorch import Board, TenonSaw

board = Board(length=600, width=90, thickness=20, wood="pine")
saw = TenonSaw(kerf=0.5)

piece, offcut = saw.cut(board, at=350)
```

<img src="operations/cut-before.svg" alt="A saw cutting a board" width="49%">
<img src="operations/cut-after.svg" alt="The piece and the offcut" width="49%">

**The boards, before and after**

|  | `board` | `piece` | `offcut` |
| --- | --- | --- | --- |
| `length` | 600 | 350 | 249.5 |
| `width` | 90 | 90 | 90 |
| `thickness` | 20 | 20 | 20 |
| `start_angle` | 90 | 90 | 90 |
| `end_angle` | 90 | 90 | 90 |
| `wood` | pine | pine | pine |
| `made_by` | None | `"saw_cut"` of `board`, output 0 | `"saw_cut"` of `board`, output 1 |
| *worked out:* `far_length` | 600 | 350 | 249.5 |

**The record of the cut**, which both new boards share as `made_by`

| `Operation` | Value |
| --- | --- |
| `kind` | `"saw_cut"` |
| `inputs` | (`board`,) |
| `params`: at, angle, kerf | `(350, 90, 0.5)` |

The piece is exactly the length asked for. The kerf, which is the wood turned to sawdust, comes out of
the offcut.

### Cut at an angle

```python
sloping, rest = saw.cut(board, at=350, angle=120)
```

<img src="operations/angled-before.svg" alt="A saw cutting a board at an angle" width="49%">
<img src="operations/angled-after.svg" alt="The two sloping pieces" width="49%">

|  | `board` | `sloping` | `rest` |
| --- | --- | --- | --- |
| `length` | 600 | 350 | 249.423 |
| `width` | 90 | 90 | 90 |
| `thickness` | 20 | 20 | 20 |
| `start_angle` | 90 | 90 | 120 |
| `end_angle` | 90 | 120 | 90 |
| `wood` | pine | pine | pine |
| `made_by` | None | `"saw_cut"` of `board`, output 0 | `"saw_cut"` of `board`, output 1 |
| *worked out:* `far_length` | 600 | 298.038 | 301.384 |

The record is the same kind, with `params` of `(350, 120, 0.5)`. An angled saw takes more than its
kerf from the edge: `kerf / sin(angle)`, which is 0.577 here.

**Can't do yet:** stop part of the way through, tilt the blade, or cut along the length.

## Placing boards

Joining needs to know where boards are, so each is first given a place in 3D. This isn't work on the
wood. It makes the `rail` and `leg` used below.

```python
from woodtorch import Board, PlacedBoard, contacts, rotation

rail = PlacedBoard(Board(length=300, width=40, thickness=40, wood="pine"))
leg = PlacedBoard(
    Board(length=300, width=40, thickness=20, wood="pine"),
    position=(40, 0, 40),
    rotation=rotation("z", 90),
)
touching = contacts(leg, rail)
```

<img src="operations/placed.svg" alt="A leg resting across the end of a rail" width="49%">

| `PlacedBoard` | `rail` | `leg` |
| --- | --- | --- |
| `board` | 300 x 40 x 40 mm | 300 x 40 x 20 mm |
| `position` | (0, 0, 0) | (40, 0, 40) |
| `rotation` | `[1, 0, 0]`<br>`[0, 1, 0]`<br>`[0, 0, 1]` | `[0, -1, 0]`<br>`[1, 0, 0]`<br>`[0, 0, 1]` |

`contacts` finds the faces that touch, here `('bottom', 'top')`: the leg's first, then the rail's. Faces are
named on the board itself, so they keep their names when it is turned.

## Glue

Glue two touching faces together.

```python
from woodtorch import Glue

glued = Glue().join(leg, "bottom", rail, "top")
```

<img src="operations/glue-before.svg" alt="Glue spread where the boards will touch" width="49%">
<img src="operations/glue-after.svg" alt="The leg pressed onto the rail" width="49%">

| `Joint` | Value |
| --- | --- |
| `kind` | `"glue"` |
| `parts` | (`leg`, `rail`) |
| `faces` | `('bottom', 'top')` |
| `params`: none | `()` |
| `advice.rating` | GOOD |
| `advice.reason` | Both faces are long grain, which wood glue holds well. |

**Doesn't record:** how much glue, or the clamps. A `Project` chooses the clamps and refuses glue where
none can reach.

## Screw

Drive a screw through the first board and into the second, square to the faces.

```python
from woodtorch import Screw

screwed = Screw(length=50, diameter=4).join(leg, "bottom", rail, "top", at=(20, 20, 40))
```

<img src="operations/screw-before.svg" alt="A screw above the leg and rail" width="49%">
<img src="operations/screw-after.svg" alt="The joint cut open to show the screw inside" width="49%">

| `Joint` | Value |
| --- | --- |
| `kind` | `"screw"` |
| `parts` | (`leg`, `rail`) |
| `faces` | `('bottom', 'top')` |
| `params`: x, y, z, length, diameter | `(20, 20, 40, 50, 4)` |
| `advice.rating` | GOOD |
| `advice.reason` | The screw has a solid grip in long grain. Drill a pilot hole first. |

The point is where the screw crosses from one board into the other, not where its head is. The second
picture is cut open there: 20 mm of the screw is in the leg, and the other 30 mm holds the rail.

**Doesn't record:** the hole. Both boards keep their original shape, and the pilot hole is only in the
instructions.

## Pencil marks and other helping steps

A woodworker also has to mark, clamp and drill. WoodTorch adds these steps when it writes the instructions,
so there is nothing for you to call and they don't change a board. This project makes the same corner as above:

```python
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
```

These are its real pictures and words. **A** is the leg and **B** is the rail. Marks are drawn in red because
red means "do this now", but yours will be in pencil.

### Measure

<img src="operations/helper-measure.svg" alt="Hook the tape on the end" width="49%">

> Hook the tape on the end. Mark 300 mm.

**Worked out from:** The cut's `at`, which is the piece's `length`. A sloping cut also gets a mark at `far_length` on the far edge.

### Draw

<img src="operations/helper-draw.svg" alt="Hold the square tight against the edge" width="49%">

> Hold the square tight against the edge. Draw a line across.

**Worked out from:** The cut's `angle`. A square line uses a try square, and a sloping one joins the two marks with a ruler.

### Mark

<img src="operations/helper-mark.svg" alt="On A, mark 20 mm from the front end and 20 mm from the right edge." width="49%">

> On A, mark 20 mm from the front end and 20 mm from the right edge.

**Worked out from:** The screw's `x`, `y` and `z`, measured from the nearest end and edge of the top board.

### Clamp

<img src="operations/helper-clamp.svg" alt="Clamp the joint, so that nothing can slide" width="49%">

> Clamp the joint, so that nothing can slide. Wipe off any extra glue. There's no room to drill beside it, so leave it until the glue sets, for as long as the bottle says. Then take it off.

**Worked out from:** The two faces that touch, and the clamps in the toolbox. The clamps chosen are kept in the step's `clamps`.

### Drill

<img src="operations/helper-drill.svg" alt="Drill a thin pilot hole 50 mm deep at the mark" width="49%">

> Drill a thin pilot hole 50 mm deep at the mark. Tape on the bit shows when to stop.

**Worked out from:** The screw's `length`, and the same place as its mark.
