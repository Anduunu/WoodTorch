"""Builds a project from plain data, such as JSON, so that it can be saved or sent.

Any number may be a formula that uses the plan's named sizes, such as
``"width / 2 - 20"``. Changing one size then changes everything that depends on it.
Angles, including those in formulas, are in degrees.
"""

from __future__ import annotations

import ast
import copy
import operator
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext

import torch
from torch import Tensor

from woodtorch._tensors import as_tensors, require
from woodtorch.board import Board
from woodtorch.connections import Glue, Screw
from woodtorch.placement import rotation
from woodtorch.project import Project
from woodtorch.tools import TenonSaw, Toolbox

_SUMS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
FUNCTIONS = {
    "sin": lambda a: torch.sin(torch.deg2rad(a)),
    "cos": lambda a: torch.cos(torch.deg2rad(a)),
    "tan": lambda a: torch.tan(torch.deg2rad(a)),
    "asin": lambda v: torch.rad2deg(torch.asin(v)),
    "acos": lambda v: torch.rad2deg(torch.acos(v)),
    "atan2": lambda rise, run: torch.rad2deg(torch.atan2(rise, run)),
    "hypot": torch.hypot, "sqrt": torch.sqrt, "abs": torch.abs, "min": torch.minimum, "max": torch.maximum,
}
_LONGEST_FORMULA = 300
_MOST_PROBLEMS = 8  # More would be too much to read.


def evaluate(value: float | str | Tensor, sizes: Mapping[str, Tensor]) -> Tensor:
    """Work out a number or formula. Only arithmetic is allowed, so it is safe to use on
    text from anyone."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Tensor)):
        raise ValueError(f"Expected a number or a formula, not {value!r}")
    if not isinstance(value, str):
        (result,) = as_tensors(value)
    else:
        if len(value) > _LONGEST_FORMULA:
            raise ValueError("This formula is too long. Split it up using named sizes")
        try:
            tree = ast.parse(value.strip(), mode="eval").body
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            raise ValueError(f"Can't read the formula {value!r}") from None
        result = _work_out(tree, sizes, value)
    require(result.isfinite(), f"{value!r} doesn't give a sensible number")
    return result


def _work_out(node: ast.AST, sizes: Mapping[str, Tensor], text: str) -> Tensor:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return as_tensors(float(node.value))[0]
    if isinstance(node, ast.Name):
        if node.id not in sizes:
            known = ", ".join(sizes) or "none yet"
            raise ValueError(f"There is no size called {node.id!r} in {text!r}. Sizes so far: {known}")
        return sizes[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SUMS:
        return _SUMS[type(node.op)](_work_out(node.left, sizes, text), _work_out(node.right, sizes, text))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SUMS:
        return _SUMS[type(node.op)](_work_out(node.operand, sizes, text))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if node.func.id in FUNCTIONS:
            values = [_work_out(argument, sizes, text) for argument in node.args]
            try:
                return FUNCTIONS[node.func.id](*values)
            except TypeError:
                raise ValueError(f"{node.func.id} has the wrong number of values in {text!r}") from None
    raise ValueError(
        f"Can't work out {text!r}. Use numbers, sizes, + - * / and: {', '.join(FUNCTIONS)}"
    )


class _Reader:
    """Reads one entry of a plan, and says which one it was if something is wrong."""

    def __init__(self, entry: object, where: str, sizes: Mapping[str, Tensor], fields: Sequence[str]) -> None:
        if not isinstance(entry, Mapping):
            raise ValueError(f"{where} must be a set of named values")
        unknown = [key for key in entry if key not in fields]
        if unknown:
            raise ValueError(f"{where} has an unknown field {unknown[0]!r}. Use: {', '.join(fields)}")
        self.entry, self.where, self.sizes = entry, where, sizes

    def __enter__(self) -> _Reader:
        return self

    def __exit__(self, kind, error, trace) -> None:
        if isinstance(error, ValueError):
            raise ValueError(f"{self.where}: {error}") from error

    def text(self, key: str, default: str | None = None) -> str:
        value = self.entry.get(key, default)
        if not isinstance(value, str) or not (value or default == ""):
            raise ValueError(f"{key!r} must be some text")
        return value

    def number(self, key: str, default: float | None = None) -> Tensor:
        value = self.entry.get(key, default)
        if value is None:
            raise ValueError(f"{key!r} is missing")
        return evaluate(value, self.sizes)

    def point(self, value: object) -> list[Tensor]:
        if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != 3:
            raise ValueError("A position needs three numbers: x, y and z")
        return [evaluate(one, self.sizes) for one in value]

    def whole(self, key: str, default: int | None = None) -> int:
        value = self.entry.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100:
            raise ValueError(f"{key!r} must be a whole number from 1 to 100")
        return value

    def flag(self, key: str) -> bool:
        value = self.entry.get(key, False)
        if not isinstance(value, bool):
            raise ValueError(f"{key!r} must be true or false")
        return value


class _Problems:
    """Gathers what is wrong with one of a plan's lists, so that it can all be fixed at once."""

    def __init__(self) -> None:
        self.found: list[str] = []

    @contextmanager
    def gather(self) -> Iterator[None]:
        try:
            yield
        except ValueError as error:
            self.found.append(str(error))

    def report(self) -> None:
        """Later lists use this one, so stop here if anything was wrong."""
        if self.found:
            more = len(self.found) - _MOST_PROBLEMS
            raise ValueError(".\n".join([*self.found[:_MOST_PROBLEMS], *([f"There are {more} more problems like these"] if more > 0 else [])]))


def _entries(plan: Mapping, key: str) -> Sequence:
    entries = plan.get(key, [])
    if not isinstance(entries, Sequence) or isinstance(entries, str):
        raise ValueError(f"{key!r} must be a list")
    return entries


PLAN_FIELDS = ("name", "sizes", "boards", "cuts", "mirror", "parts", "joins")


def plan_sizes(plan: Mapping) -> dict[str, Tensor]:
    """The plan's named sizes. Each may use those before it."""
    sizes: dict[str, Tensor] = {}
    given = plan.get("sizes", {})
    if not isinstance(given, Mapping):
        raise ValueError("'sizes' must be a set of named values")
    for name, value in given.items():
        if not isinstance(name, str) or not name.isidentifier() or name in FUNCTIONS:
            raise ValueError(f"{name!r} can't be the name of a size. Use letters and underscores")
        sizes[name] = evaluate(value, sizes)
    return sizes


# How to tell the entries in each list apart. Joins have no names, so use what they join.
_LABELS = {
    "boards": lambda entry: entry.get("name"),
    "cuts": lambda entry: entry.get("piece"),
    "parts": lambda entry: entry.get("name"),
    "joins": lambda entry: " to ".join(
        names if isinstance(names, str) else ", ".join(names) for names in (entry["a"], entry["b"])
    ),
}
PLAN_LISTS = tuple(_LABELS)


def _which(plan: Mapping, kind: str, which: str | int) -> int:
    """Where an entry is in one of a plan's lists, from its label or its number."""
    if kind not in _LABELS:
        raise ValueError(f"There is no list called {kind!r}. Use: {', '.join(PLAN_LISTS)}")
    labels = [_LABELS[kind](entry) for entry in _entries(plan, kind)]
    if not isinstance(which, str):
        if isinstance(which, bool) or which != int(which) or not 1 <= which <= len(labels):
            raise ValueError(f"There is no number {which} in {kind}, which has {len(labels)}. Count from 1")
        return int(which) - 1
    found = [index for index, label in enumerate(labels) if label == which]
    if len(found) == 1:
        return found[0]
    if found:
        numbers = " and ".join(str(index + 1) for index in found)
        raise ValueError(f"Several {kind} are called {which!r}. Say which by its number: {numbers}")
    known = "; ".join(label for label in labels if label) or "none yet"
    raise ValueError(f"There is nothing called {which!r} in {kind}. There are: {known}")


def can_edit(plan: object) -> bool:
    """Whether a plan is tidy enough for ``edit_plan``, even if it can't be built."""

    def names(value: object) -> bool:
        return isinstance(value, str) or (isinstance(value, list) and all(isinstance(one, str) for one in value))

    return (
        isinstance(plan, Mapping) and isinstance(plan.get("sizes", {}), Mapping)
        and all(isinstance(plan.get(kind, []), list) for kind in PLAN_LISTS)
        and all(isinstance(entry, Mapping) for kind in PLAN_LISTS for entry in plan.get(kind, []))
        and all(names(entry.get(side)) for entry in plan.get("joins", []) for side in ("a", "b"))
        and all(isinstance(_LABELS[kind](entry), str | None) for kind in PLAN_LISTS for entry in plan.get(kind, []))
    )


def _merge_sizes(old: Mapping, given: Mapping) -> dict:
    """Change, add or (with ``None``) remove sizes. A size can only use those before it, so
    new ones go just before the next old one in ``given``, or at the end."""
    merged, new = dict(old), {}
    for name, value in given.items():
        if value is None:
            if name not in merged:
                raise ValueError(f"There is no size called {name!r} to remove")
            del merged[name]
        elif name in merged:
            merged[name] = value
            earlier = list(merged).index(name)
            entries = list(merged.items())
            merged = dict([*entries[:earlier], *new.items(), *entries[earlier:]])
            new = {}
        else:
            new[name] = value
    return {**merged, **new}


def edit_plan(
    plan: Mapping, *, name: str | None = None, sizes: Mapping | None = None, mirror: Mapping | None = None,
    change: Sequence[Mapping] = (), add: Sequence[Mapping] = (), remove: Sequence[Mapping] = (),
) -> dict:
    """A copy of a plan with some of it changed. ``build_project`` checks the result.

    - ``sizes``: only the sizes to change or add. ``None`` removes one.
    - ``change``: each has ``list`` (such as "parts"), ``which`` and ``set``, the fields
      to change.
    - ``add``: each has ``list``, ``entry`` and optionally ``before``, as for ``which``.
    - ``remove``: each has ``list`` and ``which``.

    ``which`` is a board's or part's name, the piece that a cut makes, "a to b" for a join,
    or a number counting from 1. It always means the plan as it was before any changes.
    """
    new = copy.deepcopy(dict(plan))
    if name is not None:
        new["name"] = name
    if mirror is not None:
        new["mirror"] = dict(mirror)
    if sizes is not None:
        new["sizes"] = _merge_sizes(new.get("sizes", {}), sizes)
    lists = {kind: list(_entries(new, kind)) for kind in PLAN_LISTS}
    for one in change:
        index = _which(plan, one["list"], one["which"])
        lists[one["list"]][index] = {**lists[one["list"]][index], **one["set"]}
    gone = {(one["list"], _which(plan, one["list"], one["which"])) for one in remove}
    extra: dict[tuple[str, int], list[Mapping]] = {}
    for one in add:
        kind, before = one["list"], one.get("before")
        if kind not in lists:
            raise ValueError(f"There is no list called {kind!r}. Use: {', '.join(PLAN_LISTS)}")
        index = len(lists[kind]) if before is None else _which(plan, kind, before)
        extra.setdefault((kind, index), []).append(one["entry"])
    for kind, entries in lists.items():
        result = []
        for index in range(len(entries) + 1):
            result += extra.get((kind, index), [])
            if index < len(entries) and (kind, index) not in gone:
                result.append(entries[index])
        if result or kind in new:
            new[kind] = result
    return new


def build_project(plan: Mapping, *, toolbox: Toolbox | None = None, saw: TenonSaw | None = None) -> Project:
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
    """
    if not isinstance(plan, Mapping):
        raise ValueError("A plan must be a set of named values")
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
