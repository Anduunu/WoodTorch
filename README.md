# WoodTorch

Plan beginner-friendly DIY woodworking projects around the tools and wood you
actually have.

WoodTorch is a Python package, so you can write designs yourself or have an AI
agent do it for you. It aims to use simple joints, explain problems in plain
English and give instructions you can follow at the bench.

> **Status: early development.** You can cut boards, straight or at an angle,
> join them with screws and glue, and make a picture-led instruction booklet. A
> first version of the Studio lets you do this without writing code.
> CAD export of finished designs is planned.

Most of WoodTorch's code is written with AI. I design it, test it and check the woodworking. If an instruction looks wrong, please tell me.
[CONTRIBUTING.md](https://github.com/Anduunu/WoodTorch/blob/main/CONTRIBUTING.md) says how.

## Install

WoodTorch needs Python 3.13 or newer:

```
python -m pip install woodtorch
```

This includes the Studio. PyTorch comes with it, so the download is large.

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

It can also check a design against the tools you have:

```python
from woodtorch import Project, Toolbox, missing_tools

project = Project("Shelves", Toolbox(drill=None))  # No drill in this workshop.
# Add boards, cuts and joins, then:
for missing in missing_tools(project):
    print(missing)
```

If you have several kinds of clamp or bench, give them all, and each step uses the first that fits:

```python
from woodtorch import Clamp, QuickClamp, Toolbox

toolbox = Toolbox(clamp=Clamp(count=1), other_clamps=(QuickClamp(opens=300, count=4),))
```

`count` is how many of a clamp you have, and is 2 unless you say. No step uses more at once.

This advice comes from workshop rules of thumb, not strength calculations.

[docs/operations.md](https://github.com/Anduunu/WoodTorch/blob/main/docs/operations.md) shows what each
operation does, with pictures and the data it stores.

For everything WoodTorch can do so far, see
[examples/shelves.py](https://github.com/Anduunu/WoodTorch/blob/main/examples/shelves.py). It designs a
set of shelves and writes a printable booklet to `output/shelves.html`, with a
picture for every small action. Pieces are cut only when they are needed, but matching
pieces are all cut at once. The examples aren't in the installed package, so run them from a copy
of the repo. It takes under a minute:

```
python examples/shelves.py
```

If you repeat work in the design, the instructions explain it once. For example, this
places and joins five matching shelves, in one step:

```python
with project.repeated(5, by=(0, 0, 340)):  # Each is 340 mm above the last.
    project.place("shelf 1", shelf, position)
    project.join("shelf 1", ["left batten 1", "right batten 1"], glue=glue)
```

See [examples/tall_shelves.py](https://github.com/Anduunu/WoodTorch/blob/main/examples/tall_shelves.py) for the rest of it.

### Saving and loading designs

A design can be saved as a file, to keep or to share. It is plain data (JSON), not Python, so loading
one from someone else never runs any code. Its named sizes work like the inputs of a function: change
`width`, and formulas work out the rest. The file doesn't say which tools to use, so each person makes it with their own:

```python
from pathlib import Path
from woodtorch import Toolbox, build_project, plan_text, read_plan

plan = read_plan(Path("src/woodtorch_studio/example_designs/shoe_rack.json").read_text(encoding="utf-8"))
plan["sizes"]["width"] = 750
Path("wide_shoe_rack.json").write_text(plan_text(plan), encoding="utf-8")
project = build_project(plan, toolbox=Toolbox())  # Your own tools go here.
```

[examples/save_and_load.py](https://github.com/Anduunu/WoodTorch/blob/main/examples/save_and_load.py) does
this and then makes the instructions. A `Project` written in Python can't be saved as a file yet.

### Designs made to measure

Some designs are too clever for a plan's formulas: how many slats there are depends on how long it is, for example. These are
written in Python as a `Design`, which works everything out from a few sizes. Their instructions suit your tools, so if you have a mitre saw
they use it, and if you lack something they say which step needs it.

WoodTorch doesn't come with any. Each lives in a Python package of its own, so it can be kept private, shared or sold separately. Once one
is installed, plans can name it and the Studio lists it. See
[examples/made_to_measure.py](https://github.com/Anduunu/WoodTorch/blob/main/examples/made_to_measure.py), which makes a slatted stand of any size
and says how a package offers it.

## The Studio

The Studio is a page in your browser for designing without code. Everything runs on
your own computer:

```
python -m woodtorch_studio
```

- **Your space:** a pencil sketch of the corner of a room. Carve alcoves into its thick
  walls, and add boxes, pipes and sloping ceilings for whatever is in the way. Wood that
  passes through anything turns red, with advice on how to fix it.
- **Your helper:** a chat that sets up the room and designs with you.
- **Rough ideas:** your helper always sketches in pencil first, even for a small change,
  which it draws over your design. Choose a sketch, and it is then made properly.
- **Workshop:** a second tab with your own workshop in 3D, for everything you have to work
  with. Give it the shape of your real shed or garage, then drag things to where you keep them:
  tools on the walls, small things on a worktop, benches on the floor and wood against a wall.
- **Your tools:** choose what you own from pictures, in sections such as clamps and saws, or add your
  own versions with their real sizes. If you have two benches, add both: your instructions will use the
  second to hold up long boards and wide pieces. Add every kind of clamp too, and how many you have.
  Your instructions never use more at once, so with one clamp they hold and screw one joint at a time.
- **Your wood and screws:** each size has a card that says how many you have and how many your design uses.
  Add common sizes from pictures, or type in your own. Anything you don't have but can buy
  is dotted. Your instructions then list what to take from your workshop and what to buy.
- **Loading a design:** you needn't start from scratch. "Load design" shows pictures of example designs and your
  personal ones. Choose one, and it is made with your own tools and wood, so you can change its sizes or go straight
  to "Make instructions". "Save design" adds yours to your personal designs, or downloads it as a file to send to someone.
  Those are only on your computer, in the `personal_designs` folder beside the rest of your work.
- **Made to measure:** if you have installed any [designs made to measure](#designs-made-to-measure), they are in "Load design" too. Choose
  one, then type its sizes or drag its red dots. The Studio says what sizes will work, and lists the wood in your workshop that suits it.
- **Asking first:** if a design needs something that isn't in your workshop, a card beside the sketch
  asks whether to add it. If you say no, your helper changes the design.

To start with a design from a file, add `--open` and its name. It replaces the one you had.

The page opens straight away and shows what is loading. Loading PyTorch can take up to a
minute after your computer starts.

Your work and your workshop are saved in a `WoodTorch` folder in your home folder, and are
there when you next start. If you run the Studio from a copy of the repo, your workshop is
saved in its `workshop` folder instead, which Git ignores.

**The chat uses [Claude Code](https://claude.com/claude-code)** if it is installed and
signed in, and counts towards your own Claude usage. It can only use the Studio's tools,
not your files. Sketches use a fast model, and designs use a more careful one. To turn it off, add `--no-ai`.

You can use another AI app instead. The Studio is an
[MCP](https://modelcontextprotocol.io) server, so any app that supports MCP can design in it
while you watch. Type to it in its own window. For example, to use Claude Code in a terminal:

```
claude mcp add --transport http woodtorch http://127.0.0.1:8765/mcp
```

Your app then chooses the model. A slow one is most of the wait, so use a fast model on low
effort for sketches.

To put a different AI in the chat, write an `Assistant` and pass it to
`woodtorch_studio.server.run`. An online version with sign-in is planned.

## First goal

Two shelves held by triangular frames and joined with screws and wood glue, from
boards to finished design, with instructions a woodworker can follow. It is our
"hello world": we will build only the woods, tools and joints it needs.

## Where it is heading

- **CAD:** STEP export, alongside the instructions.
- **Your world:** the Studio has the corner of a room. Whole rooms, and fixing wood to
  walls, come later.
- **Agents:** more AIs to choose from in the Studio's chat, and an online version.
- **More tools:** hand tools first, then power tools and your own specific
  tools. Perhaps other processes, such as 3D printing, one day.
- **Optimisation and machine learning:** geometry is calculated in
  [PyTorch](https://pytorch.org), so designs can eventually be optimised or used with neural networks.

## Not for structural design

WoodTorch may give rough guidance on joints, such as where glue works poorly. It
does not check whether a finished piece is strong enough. Do not use it for buildings or anything else where
failure could hurt someone. Real joints, especially glued ones, vary widely.

## Working on WoodTorch

To change WoodTorch itself, get a copy of the repo and open a terminal in it. It is developed
with Python 3.13.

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

Run the tests, or only those for what you are changing:

```
python -m pytest
python -m pytest tests/test_needs.py
```

## License

[MIT](https://github.com/Anduunu/WoodTorch/blob/main/LICENSE)

WoodTorch is an independent project. It isn't affiliated with or endorsed by the PyTorch Foundation. PyTorch is a registered
trademark of the Linux Foundation.
