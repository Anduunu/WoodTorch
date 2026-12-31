from __future__ import annotations

from typing import NamedTuple

import torch

from woodtorch.board import Board, cot_degrees
from woodtorch.cuts import Cut


class _Line(NamedTuple):
    """Plain numbers for a board lying flat, and the line to saw along.

    The board's reference edge runs from 0 to ``length``, and its far edge from ``far_start`` to
    ``far_end``. The line goes from ``near`` to ``far``: distances along the board if it goes across,
    or how far it is from the reference edge if it goes ``along``.
    """

    length: float
    far_start: float
    far_end: float
    width: float
    thickness: float
    near: float
    far: float
    along: bool


def _lines(board: Board, cut: Cut) -> list[_Line]:
    """The line for each design in a batch."""
    along = cut.measured_from in ("reference_edge", "far_edge")
    at, angle = (torch.as_tensor(value, dtype=board.length.dtype, device=board.length.device) for value in (cut.at, cut.angle))
    whole = {"end": board.length, "far_edge": board.width}.get(cut.measured_from)
    near = at if whole is None else whole - at
    far = near if along else near + board.width * cot_degrees(angle)
    far_start = board.width * cot_degrees(board.start_angle)
    sizes = (board.length, far_start, far_start + board.far_length, board.width, board.thickness, near, far)
    rows = torch.stack(torch.broadcast_tensors(*sizes), -1).detach().double().reshape(-1, len(sizes))
    return [_Line(*row, along) for row in rows.unique(dim=0).tolist()]
