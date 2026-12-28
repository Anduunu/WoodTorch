# WoodTorch

Design woodworking projects in code, using real boards and real tools, built on
[PyTorch](https://pytorch.org).

> **Status: early development.** Boards and straight or angled saw cuts work.
> Connections, instructions and CAD export are planned.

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

## First goal

A small triangular set of shelves with two levels, held by triangular
frames and joined with screws and wood glue, from boards to finished design, with instructions a woodworker can follow. It is our "hello world": we will build only the woods,
tools and joints it needs.

## Where it is heading

- **Instructions and CAD:** step-by-step instructions first, plus STEP export.
- **Agents:** AI agents can design with the package, so woodworkers don't have
  to write code.
- **More tools:** hand tools first, then power tools and your own specific
  tools. Perhaps other processes, such as 3D printing, one day.
- **Optimisation and machine learning:** geometry is calculated in PyTorch, so
  designs can eventually be optimised or used with neural networks.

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
