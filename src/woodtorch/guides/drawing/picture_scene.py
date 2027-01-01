from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace

import torch
from torch import Tensor

from woodtorch.guides.drawing._grip_item import _grip_item
from woodtorch.guides.drawing._spot_item import _spot_item
from woodtorch.guides.drawing.axes import axes
from woodtorch.guides.drawing.board_item import board_item
from woodtorch.guides.drawing.hold_items import hold_items
from woodtorch.guides.workshop import Workshop
from woodtorch.jobs import Picture
from woodtorch.mesh import lathe, screw_mesh, strip, vector
from woodtorch.placement import PlacedBoard
from woodtorch.render import RED_PENCIL, Arrow, Item, Mark, Measure, Scene

_DOWEL = (0.86, 0.74, 0.56)


def picture_scene(picture: Picture, shop: Workshop, tools: Sequence[str] = ()) -> Scene:
    """Draw what a picture describes, with the ``tools`` that are in use. Steps that share a picture share the scene."""
    shown = tuple(name for name in tools if name in shop.kit and (name in picture.spots or (name == "clamp" and picture.grips)))
    if (id(picture), shown) not in shop.scenes:
        # Keeping the picture beside its scene stops another from being given the same id.
        shop.scenes[id(picture), shown] = picture, _draw(picture, shop, shown)
    return shop.scenes[id(picture), shown][1]


def _draw(picture: Picture, shop: Workshop, tools: Sequence[str]) -> Scene:
    turn = torch.eye(3, dtype=torch.float64) if picture.turn is None else picture.turn.double()
    at: Callable = lambda point: turn @ vector(*point)
    parts, items, notes = shop.project.parts, [], []
    moved: dict[tuple[float, ...], list[Tensor]] = {}

    def show(part: PlacedBoard, label: str, bright: bool, moved: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
        away = vector(*moved)
        if (part.board, bright) not in shop.shapes:
            shop.shapes[part.board, bright] = board_item(PlacedBoard(part.board), bright=bright)
        shape = shop.shapes[part.board, bright]
        items.append(replace(shape, mesh=shape.mesh.moved(turn @ (part.position + away), turn @ part.rotation), label=label))

    for names, bright in ((picture.also, False), (picture.busy, True)):
        for name in names:
            gone = picture.apart.get(name, (0.0, 0.0, 0.0))
            show(parts[name], f"{shop.letter(name)}#{name}" if bright and len(picture.busy) <= 8 else "", bright, gone)
            if any(gone):
                moved.setdefault(tuple(gone), []).append(parts[name].solids.flatten(0, -2).mean(0))
    for gone, middles in moved.items():  # One arrow for everything that moves together.
        middle, way = torch.stack(middles).mean(0), vector(*gone)
        notes.append(Arrow(turn @ (middle + way * 0.9), turn @ (middle + way * 0.25)))
    for name, part in picture.boards.items():
        show(part, name.strip(), True)
    if picture.steady is not None:
        for part in picture.steady.offcuts:
            show(part, "", False)
        items += hold_items(picture.steady.hold, picture.steady.width)
    for head, into, diameter, length in picture.screws:
        items.append(Item(_along(screw_mesh(length, diameter), at(head), turn @ vector(*into), length)))
    for head, into, diameter, length in picture.pegs:
        items.append(Item(_along(lathe([(diameter / 2, 0.0), (diameter / 2, length)], _DOWEL), at(head), turn @ vector(*into), length), look="colour"))
    for a, b in picture.lines:
        items.append(_line(at(a), at(b)))
    for name in tools:
        if name in picture.spots:
            items.append(_spot_item(shop.kit[name], picture.spots[name], turn))
        else:
            items += [_grip_item(shop.kit.clamps, at(upper), at(lower), turn @ vector(*inwards)) for upper, lower, inwards in picture.grips]
    notes += [Measure(at(a), at(b), turn @ vector(*side), text) for a, b, side, text in picture.measures]
    notes += [Mark(at(point)) for point in picture.marks] + [Arrow(at(a), at(b)) for a, b in picture.arrows]
    return Scene(items, notes, [at(point) for point in picture.focus])


def _along(mesh, head: Tensor, into: Tensor, length: float):
    """A screw or peg whose head is at a point. Its model stands on its tip."""
    z = -into / into.norm()
    other = vector(0, 0, 1) if abs(z[2].item()) < 0.9 else vector(1, 0, 0)
    x = torch.linalg.cross(other, z)
    x = x / x.norm()
    return mesh.moved(head - z * length, axes(x, torch.linalg.cross(z, x), z))


def _line(a: Tensor, b: Tensor) -> Item:
    """A red pencil line, which stands out on both sides of the wood so that it always shows."""
    if math.dist(a.tolist(), b.tolist()) < 1e-6:
        b = b + vector(0.1, 0, 0)
    return Item(strip(a, b, 2.2, 0.5, RED_PENCIL), outline=False, look="colour")
