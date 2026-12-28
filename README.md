# WoodTorch

Plan beginner-friendly DIY woodworking projects around the tools and wood you
actually have.

WoodTorch is a Python package, so you can write designs yourself or have an AI
agent do it for you. It aims to use simple joints, explain problems in plain
English and give instructions you can follow at the bench.

> **Status: early development.** You can cut boards, straight or at an angle,
> join them with screws and glue, and make a picture-led instruction booklet.
> CAD export of finished designs is planned.

## The idea

You start with a board and work it with tools, much as you would at the bench.
Tools behave like real ones: a saw has a width, so every cut turns some of the
board into sawdust.

```python
from woodtorch import Board, TenonSaw

board = Board(length=2400, width=89, thickness=38, wood="pine")
saw = TenonSaw(kerf=0.5)

piece, offcut = saw.cut(board, at=600)
```

All dimensions are in millimetres. `piece` is exactly 600 mm long: the saw runs on
the waste side of the line, so its kerf comes out of `offcut`.

WoodTorch also tells you when a joint is a poor choice:

```python
from woodtorch import Glue, PlacedBoard

left = PlacedBoard(piece)
right = PlacedBoard(piece, position=(600, 0, 0))
print(Glue().join(left, "end", right, "start").advice)
# Weak: At least one face is end grain, which soaks up glue and holds it poorly.
# Add screws, or rearrange the joint so that two long-grain faces meet.
```

This advice comes from workshop rules of thumb, not strength calculations.

For everything WoodTorch can do so far, see
[examples/shelves.py](examples/shelves.py). It designs a
set of shelves and writes a printable booklet to `output/shelves.html`, with a
picture for every small action. Pieces are cut only when they are needed. It takes
under a minute:

```
python examples/shelves.py
```

## First goal

Two shelves held by triangular frames and joined with screws and wood glue, from
boards to finished design, with instructions a woodworker can follow. It is our
"hello world": we will build only the woods, tools and joints it needs.

## Where it is heading

- **CAD:** STEP export, alongside the instructions.
- **Your world:** describe your space, such as an alcove, and design to fit it.
  For now, everything is built in open space.
- **Agents:** AI agents can design with the package, so woodworkers don't have
  to write code.
- **More tools:** hand tools first, then power tools and your own specific
  tools. Perhaps other processes, such as 3D printing, one day.
- **Optimisation and machine learning:** geometry is calculated in
  [PyTorch](https://pytorch.org), so designs can eventually be optimised or used with neural networks.

## Not for structural design

WoodTorch may give rough guidance on joints, such as where glue works poorly. It
does not check whether a finished piece is strong enough. Do not use it for buildings or anything else where
failure could hurt someone. Real joints, especially glued ones, vary widely.

## Setup

Developed with Python 3.13.

```
python -m venv .venv
```

Activate it:

- Windows (PowerShell): `.\.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Then install the dependencies:

```
python -m pip install -r requirements.txt
```

Run the tests:

```
python -m pytest
```

## License

[MIT](LICENSE)
