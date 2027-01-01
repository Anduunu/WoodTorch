from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext

import torch

from woodtorch.board import Board
from woodtorch.connections import Glue, Screw
from woodtorch.placement import rotation
from woodtorch.plan._build_design import _build_design
from woodtorch.plan.formulas.evaluate import evaluate
from woodtorch.plan.reading._entries import _entries
from woodtorch.plan.reading._problems import _Problems
from woodtorch.plan.reading._reader import _Reader
from woodtorch.plan.reading.plan_sizes import plan_sizes
from woodtorch.project import Project
from woodtorch.tools import Saw, TenonSaw, Toolbox

PLAN_FIELDS = ("name", "sizes", "boards", "cuts", "mirror", "parts", "joins")


def build_project(plan: Mapping, *, toolbox: Toolbox | None = None, saw: Saw | None = None) -> Project:
    """Make every cut and joint in a plan.

    A plan has these fields. Everything but ``name`` may be left out:

    - ``sizes``: named numbers or formulas.
    - ``boards``: what to buy, each with ``name``, ``length``, ``width``, ``thickness``
      and ``wood``, and optionally ``count`` for several alike. Cuts then use each in turn.
    - ``cuts``: made in order from the start of a board's reference edge. Each has
      ``board``, ``piece`` (``None`` trims off waste), ``length``, and optionally
      ``angle`` and ``times``.
    - ``parts``: where each piece goes, with ``name``, ``piece``, ``position`` and
      optionally ``turns``, such as ``[["x", 90], ["z", 90]]``, made in that order.
    - ``joins``: in building order. Each has ``a``, ``b``, ``section`` and optionally
      ``glue``, ``screw``, ``at`` and ``note``, as in ``Project.join``.
    - ``mirror``: ``side``, ``other_side``, ``axis`` and ``at``, as in
      ``Project.mirrored``. It applies to parts and joins marked ``mirrored``.

    Parts and joins may also have ``repeat``, with ``times`` and ``by``, as in
    ``Project.repeated``. The part must have a name ending in " 1".

    Everything wrong with a list, such as ``joins``, is reported together.

    A plan can instead name a whole design, as ``design``, from a package that is installed. It then has only ``name`` and
    ``sizes``: see ``find_designs``.
    """
    if not isinstance(plan, Mapping):
        raise ValueError("A plan must be a set of named values")
    if "design" in plan:
        return _build_design(plan, toolbox, saw)
    sizes = plan_sizes(plan)
    with _Reader(plan, "The plan", sizes, PLAN_FIELDS) as whole:
        project = Project(whole.text("name"), toolbox)
    saw = saw or TenonSaw(kerf=0.5)

    left_over: dict[str, Board | list[Board]] = {}
    for index, entry in enumerate(_entries(plan, "boards"), 1):
        fields = ("name", "length", "width", "thickness", "wood")
        with _Reader(entry, f"Board {index}", sizes, (*fields, "count")) as read:
            board = Board(*(read.number(key) for key in fields[1:4]), read.text("wood", "pine"))
            count = None if entry.get("count") is None else read.whole("count")
            if read.text("name") in left_over:
                raise ValueError(f"There is already a board called {read.text('name')!r}")
            left_over[read.text("name")] = project.add_stock(read.text("name"), board, count)

    pieces: dict[str, Board] = {}
    problems = _Problems()
    for index, entry in enumerate(_entries(plan, "cuts"), 1):
        with problems.gather(), _Reader(entry, f"Cut {index}", sizes, ("board", "piece", "length", "angle", "times")) as read:
            board = read.text("board")
            if board not in left_over:
                raise ValueError(f"There is no board called {board!r}")
            name = None if entry.get("piece") is None else read.text("piece")
            piece, left_over[board] = project.cut(
                saw, left_over[board], read.number("length"), read.number("angle", 90.0), name=name,
                times=read.whole("times", 1),
            )
            if name is not None:
                pieces[name] = piece
    problems.report()

    mirror = None
    if plan.get("mirror") is not None:
        with _Reader(plan["mirror"], "The mirror", sizes, ("side", "other_side", "axis", "at")) as read:
            mirror = {
                "side": read.text("side", "left"), "other_side": read.text("other_side", "right"),
                "axis": read.text("axis", "x"), "at": read.number("at"),
            }

    def mirrored(read: _Reader):
        if not read.flag("mirrored"):
            return nullcontext()
        if mirror is None:
            raise ValueError("This is marked as mirrored, but the plan has no mirror")
        return project.mirrored(**mirror)

    def repeated(read: _Reader):
        if read.entry.get("repeat") is None:
            return nullcontext()
        with _Reader(read.entry["repeat"], "The repeat", sizes, ("times", "by")) as given:
            return project.repeated(given.whole("times"), by=given.point(given.entry.get("by")))

    for index, entry in enumerate(_entries(plan, "parts"), 1):
        name = entry.get("name") if isinstance(entry, Mapping) else None
        fields = ("name", "piece", "position", "turns", "mirrored", "repeat")
        with problems.gather(), _Reader(entry, f"Part {index} ({name})", sizes, fields) as read:
            piece = read.text("piece")
            if piece not in pieces:
                raise ValueError(f"No cut makes a piece called {piece!r}")
            turned = torch.eye(3, dtype=torch.float64)
            for turn in _entries(entry, "turns"):
                if not isinstance(turn, Sequence) or len(turn) != 2:
                    raise ValueError('Each turn needs an axis and an angle, such as ["z", 90]')
                turned = rotation(turn[0], evaluate(turn[1], sizes)).double() @ turned
            with mirrored(read), repeated(read):
                project.place(read.text("name"), pieces[piece], read.point(entry.get("position")), turned)
    problems.report()

    for index, entry in enumerate(_entries(plan, "joins"), 1):
        fields = ("a", "b", "section", "glue", "screw", "at", "note", "mirrored", "repeat")
        with problems.gather(), _Reader(entry, f"Join {index}", sizes, fields) as read:
            for side in ("a", "b"):
                names = entry.get(side)
                names = [names] if isinstance(names, str) else names
                if not isinstance(names, Sequence) or not all(isinstance(n, str) for n in names):
                    raise ValueError(f"{side!r} must be the name of a part, or a list of names")
            screw = None
            if entry.get("screw") is not None:
                with _Reader(entry["screw"], "The screw", sizes, ("length", "diameter")) as size:
                    screw = Screw(size.number("length"), size.number("diameter"))
            project.section(read.text("section", "Put it together"))
            with mirrored(read), repeated(read):
                project.join(
                    entry["a"], entry["b"], glue=Glue() if read.flag("glue") else None, screw=screw,
                    at=[read.point(point) for point in _entries(entry, "at")], note=read.text("note", ""),
                )
    problems.report()
    return project
