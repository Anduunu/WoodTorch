"""Draws a workshop from the tools in it: machines and benches on the floor, small things
on a worktop, and hand tools hanging on the wall. Everything is drawn at its real size.

Seen from the front, the wall's surface is at y = 0 and the floor is at z = 0.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from woodtorch.board import Board
from woodtorch.guides import IDENTITY, axes, tool_item, wood
from woodtorch.mesh import block, lathe, vector
from woodtorch.placement import PlacedBoard, rotation
from woodtorch.render import WHITE, Camera, Item, paint
from woodtorch.tools import GlueBottle, Tool, Workbench

_PLASTER = (0.95, 0.94, 0.92)
_STEEL = (0.45, 0.45, 0.47)
_PLANK, _PLANK_THICKNESS = 150.0, 18.0
_TOWARDS_VIEWER = (-0.32, -1.0, 0.42)  # Lower and straighter than usual, to see the wall well.
_NARROWEST = 1000.0  # Of the room, so that a few tools don't fill the whole picture.
_BETWEEN_FLOOR, _BETWEEN_SMALL = 220.0, 70.0
_SHELF_HEIGHT, _SHELF_DEPTH = 900.0, 160.0


@dataclass(frozen=True)
class _Top:
    """Somewhere to stand small things: from ``left`` to ``right``, at a height."""

    left: float
    right: float
    y: float
    z: float


def _size(item: Item) -> list[float]:
    low, high = item.mesh.bounds
    return (high - low).tolist()


def _put(item: Item, x: float, y: float, z: float) -> Item:
    """Move something so that its left, back and bottom are here."""
    low, high = item.mesh.bounds
    return Item(item.mesh.moved(vector(x, y, z) - torch.stack((low[0], high[1], low[2]))))


def _hanging(tool: Tool) -> Item:
    """A tool as it hangs. Flat ones, such as a ruler, hang lengthways against the wall."""
    item = tool_item(tool, vector(0, 0, 0))
    long, wide, thick = _size(item)
    if thick >= min(long, wide):
        return item
    down, back = vector(0, 0, -1), vector(0, 1, 0)
    if long > wide:
        turn = axes(down, torch.linalg.cross(back, down), back)
    else:
        turn = axes(torch.linalg.cross(down, back), down, back)
    return tool_item(tool, vector(0, 0, 0), turn)


def _standing(tool: Tool) -> Item:
    # Glue is modelled as it is used, with its nozzle down.
    turn: Tensor = rotation("x", 180).double() if isinstance(tool, GlueBottle) else IDENTITY
    return tool_item(tool, vector(0, 0, 0), turn)


def _rows(items: Sequence[Item], width: float) -> list[list[Item]]:
    """As few rows as fit on the wall, with about as many tools on each if possible."""
    rows: list[list[Item]] = []
    used = 0.0
    for item in items:
        needed = _size(item)[0] + _BETWEEN_SMALL
        if not rows or used + needed > width:
            rows.append([])
            used = _BETWEEN_SMALL
        rows[-1].append(item)
        used += needed
    ends = [round(len(items) * i / len(rows)) for i in range(len(rows) + 1)] if rows else []
    even = [list(items[a:b]) for a, b in zip(ends, ends[1:])]
    fits = all(sum(_size(i)[0] + _BETWEEN_SMALL for i in row) + _BETWEEN_SMALL <= width for row in even)
    return even if fits else rows


def workshop_items(tools: Sequence[Tool]) -> list[Item]:
    """Everything in the picture, with each tool where its ``kept`` says."""
    items: list[Item] = []
    tops: list[_Top] = []

    # On the floor, side by side against the wall.
    x, deepest = 0.0, 300.0
    for tool in (t for t in tools if t.kept == "floor"):
        item = _put(tool_item(tool, vector(0, 0, 0)), x, -60, 0)
        items.append(item)
        width, depth, _ = _size(item)
        deepest = max(deepest, depth)
        if isinstance(tool, Workbench):
            height = -tool_item(tool, vector(0, 0, 0)).mesh.bounds[0][2].item()  # Its origin is on its top.
            middle = x + width / 2
            half = min(width, tool.top_length) / 2
            tops.append(_Top(middle - half, middle + half, -60 - depth / 2, height))
        x += width + _BETWEEN_FLOOR
    width = max(x - _BETWEEN_FLOOR, _NARROWEST)
    slack = (width - (x - _BETWEEN_FLOOR)) / 2 if x else 0.0
    items = [Item(item.mesh.moved(vector(slack, 0, 0))) for item in items]

    # On the longest worktop, or a shelf if there isn't one.
    small = [t for t in tools if t.kept == "top"]
    top = max(tops, key=lambda one: one.right - one.left, default=None)
    if top is not None:
        top = _Top(top.left + slack, top.right + slack, top.y, top.z)
    elif small:
        top = _Top(0.0, width, -_SHELF_DEPTH / 2, _SHELF_HEIGHT)
        shelf = PlacedBoard(Board(width, _SHELF_DEPTH, _PLANK_THICKNESS, "pine"), (0, -_SHELF_DEPTH, top.z - _PLANK_THICKNESS))
        items.append(wood(shelf.corners))
    hung, tallest = [t for t in tools if t.kept == "wall"], 0.0
    if top is not None:
        right = top.right - _BETWEEN_SMALL
        for tool in small:
            item = _standing(tool)
            wide, deep, high = _size(item)
            if right - wide < top.left:
                hung.append(tool)  # The worktop is full.
                continue
            items.append(_put(item, right - wide, top.y + deep / 2, top.z))
            right -= wide + _BETWEEN_SMALL
            tallest = max(tallest, high)

    # On the wall, in rows on a wooden board.
    bottom = max([one.z for one in tops] + ([top.z] if top else [_SHELF_HEIGHT])) + tallest + 60
    height = bottom
    if hung:
        for row in reversed(_rows([_hanging(tool) for tool in hung], width)):
            sizes = [_size(item) for item in row]
            gap = (width - sum(size[0] for size in sizes)) / (len(row) + 1)
            level = height + 50 + max(size[2] for size in sizes)  # They hang from the same height.
            x = gap
            for item, (wide, _, high) in zip(row, sizes):
                hanging = _put(item, x, -_PLANK_THICKNESS - 4, level - high)
                points = hanging.mesh.points
                highest = points[points[:, 2] > level - 3][:, 0]
                peg = lathe([(5, 0), (5, 34)], _STEEL, 12)
                spot = vector((highest.min() + highest.max()).item() / 2, -_PLANK_THICKNESS, level + 5)
                items += [hanging, Item(peg.moved(spot, rotation("x", 90).double()))]
                x += wide + gap
            height = level + 50
        count = max(1, round((height - bottom) / _PLANK))
        plank = (height - bottom) / count
        for index in range(count):
            board = Board(width, plank, _PLANK_THICKNESS, "pine")
            items.append(wood(PlacedBoard(board, (0, 0, bottom + index * plank), rotation("x", 90)).corners))

    left, right, up = -110.0, width + 110.0, height + 100
    if not any(t.kept == "floor" for t in tools):
        # With nothing on the floor, look only at the wall.
        return [Item(block((left, 0, _SHELF_HEIGHT - 140), (right, 60, up), _PLASTER)), *items]
    wall = block((left, 0, -40), (right, 60, up), _PLASTER)
    floor = block((left, -deepest - 200, -40), (right, 0, 0), _PLASTER)
    return [Item(wall), Item(floor), *items]


def workshop_picture(tools: Sequence[Tool], width: int = 1300, height: int = 860) -> bytes:
    """A PNG of a workshop with these tools in it."""
    items = workshop_items(tools)
    camera = Camera(torch.cat([item.mesh.points for item in items]), width, height, margin=12, towards=_TOWARDS_VIEWER)
    return paint(items, camera, background=WHITE, detail=1)[0]
