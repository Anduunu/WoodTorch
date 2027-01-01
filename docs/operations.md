# Primitive operations

<!-- Made by scripts/make_operations_sheet.py. Change that, not this. -->

Everything that WoodTorch can do to wood today, with the data before and after. All sizes are in
millimetres and angles in degrees. Every number is a PyTorch tensor, shown here as a plain number.

| Operation | Takes | Gives | Changes the wood? |
| --- | --- | --- | --- |
| [Cut](#cut) | 1 `Board`, where to cut it, and how deep if it stops part way | 2 new `Board`s, or 1 if nothing falls off | Yes |
| [Glue](#glue) | 2 `PlacedBoard`s, and a face of each or every face that touches | 1 `Joint` for each pair of faces | No |
| [Screw](#screw) | 2 `PlacedBoard`s, a face of each and a point | 1 `Joint` | No |

Operations never change what they are given. Choose any line with an arrow to open it.

[Pencil marks and other helping steps](#pencil-marks-and-other-helping-steps), such as clamping and
drilling, aren't operations. They are worked out from cuts, glue and screws.

## The board

Every operation starts from a `Board`. Its shape is five numbers: `length`, `width`, `thickness`,
`start_angle` and `end_angle`. The corners and the six faces are worked out from them. A board with
cuts that stopped part way has its laps and slots too.

<details>
<summary><b>The five numbers and six faces</b></summary>

<img src="operations/board.svg" alt="A board with its six faces named" width="49%">

`length` is measured along the reference edge. An angle of 90 is square. Less than 90 leans
towards the end as it crosses the board, and more than 90 leans back towards the start.

</details>

## Cut

Saw a board, across it or along it. Every cut here can really be made. Those with a hand saw are
shown on a bench, held as WoodTorch works out, and those with a band saw are against its fence.

<details>
<summary><b>How a cut is described</b></summary>

A `Cut` says where the line is, using the names of the board's faces:

| `Cut` | Meaning |
| --- | --- |
| `into` | The face that the saw goes in through |
| `measured_from` | The face to measure from. The cut runs level with it |
| `at` | How far the line is from that face |
| `angle` | 90 is square. Only cuts across the board, through its top or bottom, can have another angle |
| `depth` | How far in the saw goes before it stops. Leave it out to go right through |
| `waste` | The side that the kerf comes out of. Unless you say otherwise, the side that you didn't measure |

`saw.cut(board, at=350)` is a short way to write the most common one, `Cut(into="top", measured_from="start", at=350)`.

The first board returned is the one you keep, and is exactly the size asked for. The kerf, which is the wood turned to
sawdust, comes out of the other one. Both keep their faces' names, and their grain still
runs along `length`.

A cut doesn't say how the wood is held. That is worked out from the tools that you have.

</details>

<details>
<summary><b>Across the board</b></summary>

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
| `faces`: into, measured_from, waste | `('top', 'start', 'end')` |
| `params`: at, angle, kerf, depth | `(350, 90, 0.5, 20)` |

</details>

<details>
<summary><b>Across the board, at an angle</b></summary>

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

| `Operation` | Value |
| --- | --- |
| `kind` | `"saw_cut"` |
| `inputs` | (`board`,) |
| `faces`: into, measured_from, waste | `('top', 'start', 'end')` |
| `params`: at, angle, kerf, depth | `(350, 120, 0.5, 20)` |

An angled saw takes more than its kerf from the edge: `kerf / sin(angle)`, which is
0.577 here.

</details>

<details>
<summary><b>Across the board, measured from the other end</b></summary>

Use this when the piece you want is at the end of the board.

```python
from woodtorch import Cut

tail, body = saw.cut(board, Cut(into="top", measured_from="end", at=200))
```

<img src="operations/from-end-before.svg" alt="A saw cutting a board, measured from its end" width="49%">
<img src="operations/from-end-after.svg" alt="The end piece is the exact one" width="49%">

|  | `board` | `tail` | `body` |
| --- | --- | --- | --- |
| `length` | 600 | 200 | 399.5 |
| `width` | 90 | 90 | 90 |
| `thickness` | 20 | 20 | 20 |
| `start_angle` | 90 | 90 | 90 |
| `end_angle` | 90 | 90 | 90 |
| `wood` | pine | pine | pine |
| `made_by` | None | `"saw_cut"` of `board`, output 0 | `"saw_cut"` of `board`, output 1 |
| *worked out:* `far_length` | 600 | 200 | 399.5 |

| `Operation` | Value |
| --- | --- |
| `kind` | `"saw_cut"` |
| `inputs` | (`board`,) |
| `faces`: into, measured_from, waste | `('top', 'end', 'start')` |
| `params`: at, angle, kerf, depth | `(200, 90, 0.5, 20)` |

</details>

<details>
<summary><b>Along the board, to make it narrower</b></summary>

Woodworkers call this a rip cut. This one is hard with a tenon saw, as [the saw's advice](#cut) says.

```python
strip, wider = saw.cut(board, Cut(into="top", measured_from="reference_edge", at=40))
```

<img src="operations/lengthways-before.svg" alt="A saw cutting along a board" width="49%">
<img src="operations/lengthways-after.svg" alt="Two narrower boards" width="49%">

|  | `board` | `strip` | `wider` |
| --- | --- | --- | --- |
| `length` | 600 | 600 | 600 |
| `width` | 90 | 40 | 49.5 |
| `thickness` | 20 | 20 | 20 |
| `start_angle` | 90 | 90 | 90 |
| `end_angle` | 90 | 90 | 90 |
| `wood` | pine | pine | pine |
| `made_by` | None | `"saw_cut"` of `board`, output 0 | `"saw_cut"` of `board`, output 1 |
| *worked out:* `far_length` | 600 | 600 | 600 |

| `Operation` | Value |
| --- | --- |
| `kind` | `"saw_cut"` |
| `inputs` | (`board`,) |
| `faces`: into, measured_from, waste | `('top', 'reference_edge', 'far_edge')` |
| `params`: at, angle, kerf, depth | `(40, 90, 0.5, 20)` |

The sawn faces are long grain, so they glue well.

</details>

<details>
<summary><b>Along a board with a sloping end</b></summary>

This cuts `sloping`, from the angled example, along its length.

```python
near, beyond = saw.cut(sloping, Cut(into="top", measured_from="reference_edge", at=40))
```

<img src="operations/strips-before.svg" alt="A saw cutting along a board with a sloping end" width="49%">
<img src="operations/strips-after.svg" alt="Two strips of different lengths" width="49%">

|  | `sloping` | `near` | `beyond` |
| --- | --- | --- | --- |
| `length` | 350 | 350 | 326.617 |
| `width` | 90 | 40 | 49.5 |
| `thickness` | 20 | 20 | 20 |
| `start_angle` | 90 | 90 | 90 |
| `end_angle` | 120 | 120 | 120 |
| `wood` | pine | pine | pine |
| `made_by` | `"saw_cut"` of `board`, output 0 | `"saw_cut"` of `sloping`, output 0 | `"saw_cut"` of `sloping`, output 1 |
| *worked out:* `far_length` | 298.038 | 326.906 | 298.038 |

| `Operation` | Value |
| --- | --- |
| `kind` | `"saw_cut"` |
| `inputs` | (`sloping`,) |
| `faces`: into, measured_from, waste | `('top', 'reference_edge', 'far_edge')` |
| `params`: at, angle, kerf, depth | `(40, 90, 0.5, 20)` |

Both strips keep the sloping end, so they are different lengths. `length` is always along a board's own reference
edge, and for `beyond` that is the sawn one.

</details>

<details>
<summary><b>Along the board, with a band saw</b></summary>

A band saw is a machine, so the wood moves and the blade stays where it is. Nothing is clamped. The side that you
measure from slides along the fence, which is locked 40 mm from the blade, and the table holds the wood up.

```python
from woodtorch import BandSaw

band_saw = BandSaw(kerf=1)
narrow, wide = band_saw.cut(board, Cut(into="top", measured_from="reference_edge", at=40))
```

<img src="operations/band-saw-before.svg" alt="A board pushed along a band saw's fence" width="49%">
<img src="operations/band-saw-after.svg" alt="Two narrower boards" width="49%">

|  | `board` | `narrow` | `wide` |
| --- | --- | --- | --- |
| `length` | 600 | 600 | 600 |
| `width` | 90 | 40 | 49 |
| `thickness` | 20 | 20 | 20 |
| `start_angle` | 90 | 90 | 90 |
| `end_angle` | 90 | 90 | 90 |
| `wood` | pine | pine | pine |
| `made_by` | None | `"saw_cut"` of `board`, output 0 | `"saw_cut"` of `board`, output 1 |
| *worked out:* `far_length` | 600 | 600 | 600 |

| `Operation` | Value |
| --- | --- |
| `kind` | `"saw_cut"` |
| `inputs` | (`board`,) |
| `faces`: into, measured_from, waste | `('top', 'reference_edge', 'far_edge')` |
| `params`: at, angle, kerf, depth | `(40, 90, 1, 20)` |

This is the same cut as with the tenon saw, but the band saw's kerf is wider, so `wide` is a little smaller. The fence
goes up to 300 mm from the blade, and wood up to 150 mm thick fits under the guides.

**Staying safe:** Keep your fingers out of line with the blade, and use a push stick near the end of the cut. Wear eye protection, but no gloves or loose sleeves. Read the machine's manual first.

**Can't do yet:** appear in a project's instructions, because they can't explain a band saw.

</details>

<details>
<summary><b>Through the thickness, with a band saw</b></summary>

Woodworkers call this resawing. The board stands on its edge, with its bottom against the fence.

```python
lower, upper = band_saw.cut(board, Cut(into="far_edge", measured_from="bottom", at=10))
```

<img src="operations/thinner-before.svg" alt="A board standing on its edge against a band saw's fence" width="49%">
<img src="operations/thinner-after.svg" alt="Two thinner boards" width="49%">

|  | `board` | `lower` | `upper` |
| --- | --- | --- | --- |
| `length` | 600 | 600 | 600 |
| `width` | 90 | 90 | 90 |
| `thickness` | 20 | 10 | 9 |
| `start_angle` | 90 | 90 | 90 |
| `end_angle` | 90 | 90 | 90 |
| `wood` | pine | pine | pine |
| `made_by` | None | `"saw_cut"` of `board`, output 0 | `"saw_cut"` of `board`, output 1 |
| *worked out:* `far_length` | 600 | 600 | 600 |

| `Operation` | Value |
| --- | --- |
| `kind` | `"saw_cut"` |
| `inputs` | (`board`,) |
| `faces`: into, measured_from, waste | `('far_edge', 'bottom', 'top')` |
| `params`: at, angle, kerf, depth | `(10, 90, 1, 90)` |

A tenon saw can't do this, because its stiff back stops it and nothing would be left to hold.

</details>

<details>
<summary><b>Which cuts suit the saw</b></summary>

Where a cut goes doesn't depend on the saw, but how practical it is does. Ask the saw:

```python
across = saw.advice(board, Cut(into="top", measured_from="start", at=350))
along = saw.advice(board, Cut(into="top", measured_from="reference_edge", at=40))
through = saw.advice(board, Cut(into="start", measured_from="bottom", at=10))
```

|  | `worst` | `reason` | `fix` |
| --- | --- | --- | --- |
| `across` | GOOD | A tenon saw suits this cut. | None needed |
| `along` | HARD | This cut goes 600 mm along the grain, which is slow and hard to keep straight with a tenon saw. | Use a rip saw, or buy wood that is already the right size. |
| `through` | IMPOSSIBLE | This cut is 600 mm deep, but a tenon saw can only go 70 mm deep, because the stiff back above its blade won't fit into the cut. | Go in through a side where the wood is thinner, use thinner wood, or use a saw without a stiff back, such as a rip saw along the grain or a panel saw across it. |

A tenon saw works this out from two of its sizes, which you can set:

| `TenonSaw` | Value | Past it |
| --- | --- | --- |
| `max_depth`: blade below the stiff back | 70 | The cut is refused, because the back won't fit into it |
| `max_along_grain`: half of `blade_length`, unless you set it | 150 | The cut is made, but the advice is that it's hard. This is a rule of thumb |

Depth is straight in from the face that the saw enters. Cuts across the grain have no greatest distance.

</details>

<details>
<summary><b>Which saw is easiest</b></summary>

When several saws can make a cut, `rank_saws` puts them in order. This is the cut along the board:

```python
from woodtorch import rank_saws

saws = [saw, band_saw]
ranked = rank_saws(saws, board, Cut(into="top", measured_from="reference_edge", at=40))
easiest, advice = ranked[0]
```

| Cut in the 600 x 90 x 20 board | First | Second |
| --- | --- | --- |
| Across, 200 from the start | tenon saw (GOOD, 2) | band saw (GOOD, 1) |
| Along, 40 from the reference edge | band saw (GOOD, 3) | tenon saw (HARD, 1) |
| Through, to make it 10 thick | band saw (GOOD, 3) | No other can |

A saw that suits the cut comes before one that finds it hard. After that, each saw's `convenience` decides:

| `convenience` | `TenonSaw` | `BandSaw` |
| --- | --- | --- |
| `across` | 2 | 1 |
| `along` | 1 | 3 |
| `through` | 1 | 3 |

3 is what the saw is made for, 2 is what it does well, and 1 is what another saw would do more easily. These are rules
of thumb. A `Project` can be given a list of saws, and uses the first one for each cut. Instructions can't explain a
band saw yet.

</details>

<details>
<summary><b>How the wood is held</b></summary>

The wood must be held in two places, or it can turn. Both must be on the same side of the line and clear of the saw.
WoodTorch looks for places that a real clamp can reach, using the sizes of your own tools:

```python
from woodtorch import FoldingWorkbench, Table, Toolbox
from woodtorch.holding import first_hold

toolbox = Toolbox(bench=Table(), other_benches=(FoldingWorkbench(),))
hold = first_hold(board, Cut(into="top", measured_from="start", at=350), toolbox)
```

| Cut | Bench | Held by | Clamps at x, y |
| --- | --- | --- | --- |
| Across the board | Sturdy table | 2 F-clamps | (77, 42), (237, 42) |
| At an angle | Sturdy table | 2 F-clamps | (67, 42), (201, 42) |
| From the other end | Sturdy table | 2 F-clamps | (92, 42), (278, 42) |
| Along the board | Sturdy table | 2 F-clamps | (25, 70), (575, 70) |
| Along a sloping board | Folding workbench | 2 F-clamps | (83, 70), (226, 80) |

- A table needs two clamps. A folding workbench's jaws count as both places if two pegs grip the wood.
- The longer side of a cut across a board must be at least 85 mm for two F-clamps, or 189 mm for two pegs.
- Jaws can't hold wood for a cut along a board, because the saw would run between them and into the bench.

A `Project` refuses a cut that nothing can hold the wood for. If other tools could, `missing_tools` says which.

</details>

<details>
<summary><b>What cuts can't do yet</b></summary>

- Go through a board that has a lap in it. Cut it to size first, then cut its laps.
- Make a board thinner with a hand saw. This cut goes right through from the start, which leaves nothing below it to hold the wood by. Buy wood that is already the right size. A band saw can do it, but
  has no instructions yet.
- Tilt the blade, for a sloping edge.
- Go in a `Project`, unless they are across the board and measured from its start. There are no instructions for the
  others yet, so a project refuses them.

</details>

**Stopping part way.** With a `depth`, the same cut stops inside the board. Two that meet make half of a half-lap joint.

<details>
<summary><b>Cut a half-lap with a tenon saw</b></summary>

A `Cut` with a `depth` stops part way. Two of these that meet take a block off the end of a board, which leaves it L-shaped. The **shoulder** goes across the board,
and the **cheek** goes into its end:

```python
from woodtorch import Board, Cut

square = Board(length=300, width=40, thickness=40, wood="pine")
shoulder = Cut(into="top", measured_from="start", at=40, depth=20, waste="start")
cheek = Cut(into="start", measured_from="bottom", at=20, depth=40)

slotted, _ = saw.cut(square, shoulder)
lapped, waste = saw.cut(slotted, cheek)
```

<img src="operations/tenon-shoulder.svg" alt="A tenon saw cutting the shoulder, with the board flat on a bench" width="49%">
<img src="operations/tenon-cheek.svg" alt="A tenon saw cutting the cheek, with the board standing in a bench's jaws" width="49%">
<img src="operations/lap-pieces.svg" alt="The L-shaped board and the block that fell off" width="49%">
<img src="operations/lap-faces.svg" alt="The L-shaped board, with its new faces named" width="49%">

|  | `square` | `slotted` | `lapped` | `waste` |
| --- | --- | --- | --- | --- |
| `length` | 300 | 300 | 300 | 39.5 |
| `width` | 40 | 40 | 40 | 40 |
| `thickness` | 40 | 40 | 40 | 19.5 |
| `start_angle` | 90 | 90 | 90 | 90 |
| `end_angle` | 90 | 90 | 90 | 90 |
| `wood` | pine | pine | pine | pine |
| `laps` | none | none | `Lap("start", "top", 40, 20)` | none |
| `slots` | 0 | 1 | 0 | 0 |
| `made_by` | None | `"saw_cut"` of `square`, output 0 | `"saw_cut"` of `slotted`, output 0 | `"saw_cut"` of `slotted`, output 1 |
| *worked out:* `far_length` | 300 | 300 | 300 | 39.5 |

| `Operation` | Shoulder | Cheek |
| --- | --- | --- |
| `kind` | `"saw_cut"` | `"saw_cut"` |
| `inputs` | (`square`,) | (`slotted`,) |
| `faces`: into, measured_from, waste | `('top', 'start', 'start')` | `('start', 'bottom', 'top')` |
| `params`: at, angle, kerf, depth | `(40, 90, 0.5, 20)` | `(20, 90, 0.5, 40)` |

- **The first cut** leaves a slot, and nothing falls off, so its second result is `None`.
- **The second cut** meets it, so the block between them falls off.
- **Kerf:** it comes out of the side called `waste`. That is usually the side that you didn't measure. The shoulder is
  measured from the end that falls off, so it has to say so.
- **Holding:** the board lies flat for the shoulder, held in two places. For the cheek it stands in a folding workbench's
  jaws, with 50 mm showing. More than 4 times its thickness would wobble, so that is refused.
- **Length:** the cheek is as deep as the lap is long, and a tenon saw stops at 70 mm.
- **Finish:** real saws leave the cheek rough, so it is pared flat with a chisel. That doesn't change these numbers.
  Chisels are planned.

</details>

<details>
<summary><b>Cut a half-lap with a band saw</b></summary>

These are the same two cuts, but into the bottom, to fit the board above. The board stands on its edge and is pushed
into the blade, then pulled back:

```python
band_slotted, _ = band_saw.cut(square, Cut(into="bottom", measured_from="start", at=40, depth=20, waste="start"))
band_lapped, band_waste = band_saw.cut(band_slotted, Cut(into="start", measured_from="top", at=20, depth=40))
```

<img src="operations/band-shoulder.svg" alt="A band saw cutting the shoulder, with the board's end against the fence" width="49%">
<img src="operations/band-cheek.svg" alt="A band saw cutting the cheek, with the board's side against the fence" width="49%">

|  | `square` | `band_slotted` | `band_lapped` | `band_waste` |
| --- | --- | --- | --- | --- |
| `length` | 300 | 300 | 300 | 39 |
| `width` | 40 | 40 | 40 | 40 |
| `thickness` | 40 | 40 | 40 | 19 |
| `start_angle` | 90 | 90 | 90 | 90 |
| `end_angle` | 90 | 90 | 90 | 90 |
| `wood` | pine | pine | pine | pine |
| `laps` | none | none | `Lap("start", "bottom", 40, 20)` | none |
| `slots` | 0 | 1 | 0 | 0 |
| `made_by` | None | `"saw_cut"` of `square`, output 0 | `"saw_cut"` of `band_slotted`, output 0 | `"saw_cut"` of `band_slotted`, output 1 |
| *worked out:* `far_length` | 300 | 300 | 300 | 39 |

| `Operation` | Shoulder | Cheek |
| --- | --- | --- |
| `kind` | `"saw_cut"` | `"saw_cut"` |
| `inputs` | (`square`,) | (`band_slotted`,) |
| `faces`: into, measured_from, waste | `('bottom', 'start', 'start')` | `('start', 'top', 'bottom')` |
| `params`: at, angle, kerf, depth | `(40, 90, 1, 20)` | `(20, 90, 1, 40)` |

| | Tenon saw | Band saw |
| --- | --- | --- |
| Block that falls off | 39.5 x 40 x 19.5 mm | 39 x 40 x 19 mm |
| Longest lap | 70 mm | No limit from the blade |
| Widest board | No limit from the blade | 150 mm, because it stands on its edge |
| Convenience for the cheek | 1, GOOD | 3, GOOD |

Both laps are exactly the size asked for, because the band saw's wider kerf only comes out of the waste. So a board
from each saw still fits together. `rank_saws` chooses between them, as it does for any cut.

**Staying safe:** Keep your fingers out of line with the blade, and use a push stick near the end of the cut. Wear eye protection, but no gloves or loose sleeves. Read the machine's manual first.

**Can't do yet:** check that fingers stay clear, or say when to use a push stick.

</details>

<details>
<summary><b>How an L-shaped board is stored</b></summary>

- **The sizes stay those of the whole board.** `laps` says what is missing, and `volume` leaves it out:
  480000 mm³ becomes 448000 mm³.
- **New faces:** the cheek is the wide one and the shoulder is the step. The two faces beside the lap are now
  L-shaped, so each is in two parts, such as `reference_edge` and `reference_edge_at_start`.
- **Slots** are cuts that haven't met another. They count towards `volume`, but are too thin to change the faces.
- A lap can go into the top, the bottom or either edge, and each end of a board can have one.

</details>

<details>
<summary><b>What cuts with a depth can't do yet</b></summary>

- Make a lap in the middle of a board, or in a sloping end.
- Stop part way along a board, for a groove.
- Say how to hold a board on its edge, for a hand-sawn lap into an edge.
- Go in a `Project`, because there are no instructions for them.

There are other ways to cut a half-lap. [half-laps.md](half-laps.md) lists them in order, with what each needs and
where that came from.

</details>

## Placing boards

Joining needs to know where boards are, so each is first given a place in 3D. This isn't work on the
wood. It makes the `rail` and `leg` used below.

<details>
<summary><b>Place the rail and leg</b></summary>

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

</details>

## Glue

Glue two touching faces together, or every pair that touches.

<details>
<summary><b>Glue the leg to the rail</b></summary>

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

</details>

<details>
<summary><b>Glue a half-lap, where several faces touch</b></summary>

These are the two L-shaped boards from [Cut](#cut). The rail was cut with a tenon saw and the leg
with a band saw. The leg's lap goes into its bottom, so it drops onto the rail's:

```python
lap_rail = PlacedBoard(lapped)
lap_leg = PlacedBoard(band_lapped, position=(40, 0, 0), rotation=rotation("z", 90))
```

`join_all` finds every pair of faces that touch and glues them all. `combine_glue` then judges them together:

```python
from woodtorch import combine_glue

glued_faces = Glue().join_all(lap_leg, lap_rail)
glue_advice = combine_glue([joint.advice for joint in glued_faces])
```

<img src="operations/lap-glue-before.svg" alt="Glue on the rail's cheek and shoulder, with the leg above" width="49%">
<img src="operations/lap-glue-after.svg" alt="The two L-shaped boards together, flush on top" width="49%">

The leg's own shoulder is glued too, but its lap hides most of it here. There is a `Joint` for each pair, best first:

| Leg's face | Rail's face | `advice.rating` | `advice.reason` |
| --- | --- | --- | --- |
| `cheek_at_start` | `cheek_at_start` | GOOD | Both faces are long grain, which wood glue holds well. |
| `shoulder_at_start` | `far_edge_at_start` | WEAK | At least one face is end grain, which soaks up glue and holds it poorly. |
| `reference_edge_at_start` | `shoulder_at_start` | WEAK | At least one face is end grain, which soaks up glue and holds it poorly. |

| `glue_advice` | Value |
| --- | --- |
| `rating` | GOOD |
| `reason` | The long-grain faces hold this joint. Glue the end grain too, but it adds little. |

The best pair decides, because that is what holds the joint. The shoulders are end grain against long grain, so they
are weak, but they don't make the cheeks any worse.

**Doesn't consider:** how big each pair of faces is, or whether a clamp can reach.

</details>

## Screw

Drive a screw through the first board and into the second, square to the faces.

<details>
<summary><b>Screw the leg to the rail</b></summary>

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

</details>

<details>
<summary><b>Screw a half-lap as well</b></summary>

This uses the same two boards as the glued half-lap above. The screw goes through the cheeks:

```python
from woodtorch import combine_glue_and_screws

lap_screw = Screw(length=35, diameter=4).join(
    lap_leg, "cheek_at_start", lap_rail, "cheek_at_start", at=(20, 20, 20)
)
advice = combine_glue_and_screws(glue_advice, [lap_screw.advice])
```

<img src="operations/lap-screw-before.svg" alt="A screw above the half-lap" width="49%">
<img src="operations/lap-screw-after.svg" alt="The half-lap cut open to show the screw in both halves" width="49%">

| `Joint` | Value |
| --- | --- |
| `kind` | `"screw"` |
| `parts` | (`lap_leg`, `lap_rail`) |
| `faces` | `('cheek_at_start', 'cheek_at_start')` |
| `params`: x, y, z, length, diameter | `(20, 20, 20, 35, 4)` |
| `advice.rating` | WEAK |
| `advice.reason` | Less than half of the screw is in the second board, so it has little to grip. |

Each board is only 20 mm thick at its lap, and WoodTorch measures that, not the whole 40 mm. A longer screw would come
out of the other side, so a screw alone is always weak in a half-lap with equal halves. With the glue as well:

| `advice` | Value |
| --- | --- |
| `rating` | GOOD |
| `reason` | The glue holds this joint. The screws clamp it while the glue dries. |

</details>

## Pencil marks and other helping steps

A woodworker also has to mark, clamp and drill. WoodTorch adds these steps when it writes the instructions,
so there is nothing for you to call and they don't change a board.

These are real pictures and words from the instructions. **A** is the leg and **B** is the rail. Marks are drawn
in red because red means "do this now", but yours will be in pencil.

<details>
<summary><b>The project that these steps come from</b></summary>

This makes the same corner as above:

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

</details>

<details>
<summary><b>Measure</b></summary>

<img src="operations/helper-measure.svg" alt="Hook the tape on the end" width="49%">

> Hook the tape on the end. Mark 300 mm.

**Worked out from:** The cut's `at`, which is the piece's `length`. A sloping cut also gets a mark at `far_length` on the far edge.

</details>

<details>
<summary><b>Draw</b></summary>

<img src="operations/helper-draw.svg" alt="Hold the square tight against the edge" width="49%">

> Hold the square tight against the edge. Draw a line across.

**Worked out from:** The cut's `angle`. A square line uses a try square, and a sloping one joins the two marks with a ruler.

</details>

<details>
<summary><b>Mark</b></summary>

<img src="operations/helper-mark.svg" alt="On A, mark 20 mm from the front end and 20 mm from the right edge." width="49%">

> On A, mark 20 mm from the front end and 20 mm from the right edge.

**Worked out from:** The screw's `x`, `y` and `z`, measured from the nearest end and edge of the top board.

</details>

<details>
<summary><b>Clamp</b></summary>

<img src="operations/helper-clamp.svg" alt="Clamp the joint, so that nothing can slide" width="49%">

> Clamp the joint, so that nothing can slide. Wipe off any extra glue. There's no room to drill beside it, so leave it until the glue sets, for as long as the bottle says. Then take it off.

**Worked out from:** The two faces that touch, and the clamps in the toolbox. The clamps chosen are kept in the step's `clamps`.

</details>

<details>
<summary><b>Drill</b></summary>

<img src="operations/helper-drill.svg" alt="Drill a thin pilot hole 50 mm deep at the mark" width="49%">

> Drill a thin pilot hole 50 mm deep at the mark. Tape on the bit shows when to stop.

**Worked out from:** The screw's `length`, and the same place as its mark.

</details>
