# How to cut a half-lap

Guidance for anyone, human or AI, who is planning how a half-lap gets cut.

**What works today:** the saw cuts in ways 2 to 4, using a `Cut` with a `depth`. See
[operations.md](operations.md#cut). Instructions explain only way 4, with the `SawNotch` job. **Planned:** way 1, and
instructions for the others. Ways 2 and 3 still leave out the chisel, which doesn't change the shape.

A half-lap removes a block from each board, usually half the thickness, so that the two fit together flush.

- The **shoulder** is the small step that the other board butts against.
- The **cheek** is the wide, flat face that the other board lies on. It is long grain, so it is where glue holds.

## The rule

**Cut the shoulder first, and always finish with a chisel.** The ways below only differ in how most of the waste comes
out. None leaves a cheek flat enough by itself. The one exception is a small notch sawn in way 4, for someone without a
chisel: its cheek is only as wide as the board is thick, so 80 grit paper round a square offcut flattens it.

## Priorities

Go down the list and use the first way whose needs are all met. If none is, don't make a half-lap: lay one board on
the other instead, or choose another joint.

| | Way | Use it when | Needs |
| --- | --- | --- | --- |
| 1 | **Cross cuts, then chisel** | Any size of wood, including timber framing. This is the usual choice. | A tenon saw, a chisel, a mallet, and a bench with two places to hold the wood |
| 2 | **Saw down the cheek, then chisel** | Small wood that can stand upright, such as a 1x2, with a lap of 70 mm or less | A tenon saw, a chisel, and a bench with jaws |
| 3 | **Band saw, then chisel** | Someone has a band saw. It would be the easiest way. WoodTorch can work out the cuts, but **don't put it in instructions yet**. | A band saw, a chisel, and checks for fingers and push sticks, which aren't written |
| 4 | **Saw both cuts lying down** | A notch in an *edge* of thin wood, such as where a 1x2 hooks over a rail. Use it before way 2 there. | A tenon saw, a bench with two places to hold the wood, and a chisel or 80 grit paper |

### 1. Cross cuts, then chisel

1. Lay the board flat, held in two places, exactly as for any cut across a board.
2. Saw the shoulder down to the depth line, on the waste side.
3. Saw more cuts across the waste, close together, all to the same depth.
4. Break out the slices, then pare the cheek flat with a chisel. Work from each edge towards the middle, because
   paring right across can split wood off the far edge.

It comes first because the board never has to stand up, so nothing wobbles, and it works for laps of any length.

### 2. Saw down the cheek, then chisel

1. Saw the shoulder with the board flat, as above.
2. Stand the board in the bench's jaws and saw down from the end to meet the shoulder.
3. Pare the cheek flat with a chisel, from each edge towards the middle.

- **Wobble:** the less wood that sticks out of the jaws, the better. Show only the lap and about 10 mm more, and don't
  do it if that is over 4 times the wood's thickness. A 1x2 is about 2.5 times. *Both numbers are our guesses, not from a
  source, and the code uses them. Check them with a woodworker.*
- **Length:** the saw goes as deep as the lap is long. A tenon saw's stiff back stops it at about 70 mm.
- **Holding:** jaws grip in one place, but WoodTorch's rule is two for every cut. `holding` makes an exception for this, with
  the limits above. It also refuses a board that is longer than the bench is high.

### 3. Band saw, then chisel

The board stands on its edge, and the fence keeps both cuts straight. But hands push the wood, so clamp checks don't apply. See the TODO in
`src/woodtorch/holding/find_hold.py` for what must be checked first.

### 4. Saw both cuts lying down

1. Hold the board on its other edge and saw the shoulder down to the depth line.
2. Lay it on its side and saw in from the end, along the depth line, until the block drops off.
3. Slice off any ridge with a chisel. Without one, use the tip of the saw in the corner, then abrasive paper.

The second cut goes down through the thickness of the wood, so the board never has to stand up. That is why it suits
thin wood notched in an edge, and not a lap in a wide face.

## What to add to WoodTorch

- A mallet, and clearing waste with the chisel. Clearing waste with a chisel also allows longer laps, and laps in
  the middle of a board.
- This list in code. `rank_saws` already does the same for saws: what suits the cut first, then what is easiest.
- A job for the first way, as another technique beside way 4. Add the others later.

## References

Read on 2027-01-01. Each says only what is written beside it.

**Pages that were read**

- [Fine Woodworking: Cutting the Half-Lap](https://www.finewoodworking.com/project-guides/joinery/cutting-the-half-lap), by
  Chris Gochnour. Only the free part. Saws the shoulder, then saws the cheek in stages down from the end, then uses a wide
  chisel from the edge towards the middle. Warns that long, accurate cuts down the grain are hard with a backsaw.
- [This Old House: Creating Half-Lap Joints](https://www.thisoldhouse.com/woodworking/21019231/creating-half-lap-joints).
  Shoulder first, then "closely spaced" cuts across, then a chisel to clear and smooth. It gives no distance.
- [The Joiner's Bench: Cutting Half-Lap Joints](https://thejoinersbenchco.com/posts/cutting-half-lap-joints-step-by-step).
  Shoulder first with a tenon saw, cuts across the waste, then a chisel from both ends towards the middle. Holds the
  wood in a vise.
- [KM Tools: How to Cut a Half-Lap](https://kmtools.com/blogs/news/how-to-cut-a-half-lap). Mostly a table saw. By hand,
  saw on the waste side and pare to the line. Explains why to work from the edges inwards.
- [MT Copeland: How to Make a Half-Lap Joint](https://mtcopeland.com/blog/how-to-make-a-half-lap-joint/). A circular saw,
  not a hand saw. Shoulders first, many cuts "similar to a comb", then a chisel.
- [Axminster: How to Make a Halving Joint](https://www.axminstertools.com/ideas-advice/how-to-make-a-halving-joint). Partly
  read. The board is clamped to the bench, the shoulders are sawn to depth, then the waste is chiselled.

**Seen only in search results, because the pages wouldn't load for us.** Read them before relying on them.

- [Common Woodworking: Cutting the Tenon](https://commonwoodworking.com/courses/mortise-and-tenon/8-cutting-the-tenon/).
  Stands the wood upright to saw a tenon's cheek, which is the same kind of cut.
- [LumberJocks: a vise for resawing](https://www.lumberjocks.com/threads/best-way-to-make-a-vise-for-resawing.358083/).
  A forum post that starts with the wood just above the jaws to reduce vibration.

**Not from a source:** that cross cuts suit timber framing, and that every lap is finished with a chisel, came from this
project's owner. So did way 4 and its abrasive paper, from instructions that they had already written. The sources agree about the chisel. We found nothing about standing wood up in a folding workbench.
