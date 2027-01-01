from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.board import OPPOSITE, Board, Lap, cot_degrees
from woodtorch.placement._faces import _FACES

_Range = tuple[Tensor, Tensor]


def _lapped_shape(board: Board) -> tuple[Tensor, dict[str, Tensor]]:
    """The shape of a board with laps, in its own frame.

    Gives the six-sided solids that it is made of, with shape ``(..., solids, 8, 3)``, and the
    corners of each face by name. The first six names are the usual ones, in the usual order.
    """
    zero = torch.zeros_like(board.length)
    laps = {lap.end: lap for lap in board.laps}
    every = (zero, board.width), (zero, board.thickness)
    # Where each end is along the board, at the reference edge and at the far edge.
    whole = {
        "start": (zero, board.width * cot_degrees(board.start_angle)),
        "end": (board.length, board.length + board.width * cot_degrees(board.end_angle)),
    }
    shoulder = {"start": lambda lap: lap.length, "end": lambda lap: board.length - lap.length}
    inner = {end: (shoulder[end](laps[end]),) * 2 if end in laps else whole[end] for end in whole}

    body = _solid(inner["start"], inner["end"], *every)
    thin, steps = {}, {}
    for end, lap in laps.items():
        left, gone = _sections(board, lap)
        thin[end] = _solid(*((whole["start"], inner["start"]) if end == "start" else (inner["end"], whole["end"])), *left)
        steps[end] = _solid(inner["start"], inner["end"], *gone)

    faces, beside = {}, {}
    for name, corners in _FACES.items():
        if name in whole:
            solid = thin.get(name, body)
        else:
            # The face opposite a lap isn't cut, so it runs the whole way to that end.
            ends = [whole[end] if end in laps and laps[end].into == OPPOSITE[name] else inner[end] for end in whole]
            solid = _solid(*ends, *every)
            for end, lap in laps.items():
                if name not in (lap.into, OPPOSITE[lap.into]):
                    beside[f"{name}_at_{end}"] = thin[end][..., list(corners), :]
        faces[name] = solid[..., list(corners), :]
    for end, lap in laps.items():
        faces[f"cheek_at_{end}"] = thin[end][..., list(_FACES[lap.into]), :]
        faces[f"shoulder_at_{end}"] = steps[end][..., list(_FACES[end]), :]
    return torch.stack(torch.broadcast_tensors(body, *thin.values()), -3), {**faces, **beside}


def _sections(board: Board, lap: Lap) -> tuple[tuple[_Range, _Range], tuple[_Range, _Range]]:
    """The wood left beside a lap and the wood that is gone, each as ranges across the width and thickness."""
    zero, level = torch.zeros_like(board.length), lap.into in ("top", "bottom")
    size = board.thickness if level else board.width
    if lap.into in ("top", "far_edge"):
        left, gone = (zero, size - lap.depth), (size - lap.depth, size)
    else:
        left, gone = (lap.depth, size), (zero, lap.depth)
    if level:
        return ((zero, board.width), left), ((zero, board.width), gone)
    return (left, (zero, board.thickness)), (gone, (zero, board.thickness))


def _solid(start: _Range, end: _Range, across: _Range, through: _Range) -> Tensor:
    """Eight corners, in the order that ``_FACES`` uses."""
    outline = ((start[0], across[0]), (end[0], across[0]), (end[1], across[1]), (start[1], across[1]))
    flat = [value for z in through for x, y in outline for value in (x, y, z)]
    return torch.stack(torch.broadcast_tensors(*flat), dim=-1).unflatten(-1, (8, 3))
