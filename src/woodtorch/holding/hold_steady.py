from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch import Tensor

from woodtorch.board import DIMENSION, Board
from woodtorch.cuts import Cut
from woodtorch.holding.find_hold import find_hold
from woodtorch.holding.hold import Hold
from woodtorch.holding.steady import Steady
from woodtorch.holding.way import Way
from woodtorch.holding.ways_to_hold import ways_to_hold
from woodtorch.placement import PlacedBoard, rotation
from woodtorch.tools import Toolbox

_WIDE_ENOUGH = 38.0  # For a clamp to press on, without slipping off.
_SCRAP = 19.0  # How thick an offcut that lies over the wood is.
_PAD = 26.0  # A clamp's pad slips off anything narrower.
_LEAST = 25.0  # Less than this, or than its width, can't be held still, even under a long offcut.
_BRIDGE = 300.0  # How much longer than the wood that offcut is.
_TURNS = {"top": (), "bottom": (("x", 180.0),), "reference_edge": (("x", -90.0),), "far_edge": (("x", 90.0),)}


def hold_steady(board: Board, up: str, at: float, toolbox: Toolbox) -> Steady | None:
    """Hold ``board`` with the face ``up`` on top, so that it can be sawn ``at`` this distance from its start.

    The longer side stays on the bench, and everything past the line hangs over its end. Offcuts help where the wood is
    too narrow or too short to clamp on its own. ``None`` if there is too little to hold.
    """
    sizes = board.length.item(), board.width.item(), board.thickness.item()
    found = _find(*sizes, up, at, tuple(ways_to_hold(toolbox)))
    if found is None:
        return None
    hold, width, help, offcuts, shift = found
    part = _lying(board, up).moved(torch.tensor((shift, 0.0, 0.0), dtype=torch.float64))
    return Steady(hold, part, width, help, offcuts)


@lru_cache(maxsize=2048)
def _find(length: float, width: float, thickness: float, up: str, at: float, ways: tuple[Way, ...]) -> tuple[Hold, float, str, tuple[PlacedBoard, ...], float] | None:
    """The same for plain sizes. It is slow, so it is remembered by the benches and clamps alone: no other tool changes it."""
    height, across = (thickness, width) if DIMENSION[up] == "thickness" else (width, thickness)
    from_start, held = length - at >= at, max(at, length - at)
    for way in ways:
        for help in ("", "beside" if height > across else "over", "bridge"):
            if help and (not way.clamps or (help != "bridge" and across >= _WIDE_ENOUGH) or held < max(_LEAST, across)):
                continue
            if not help and way.clamps and across < _PAD:
                continue
            wide, tall, long, offcuts = across, height, length, ()
            if help == "beside" or (help == "bridge" and height > across):
                more = math.ceil(_WIDE_ENOUGH / across - 1e-9) - 1
                wide = across * (more + 1)
                offcuts = tuple(_block((0, across * (i + 1), 0), length, across, height) for i in range(more))
            if help in ("over", "bridge"):
                wide, tall = max(wide, _WIDE_ENOUGH), height + _SCRAP
                long = length + _BRIDGE if help == "bridge" else length
                start, end = (at + 5, long) if from_start else (length - long, at - 5)
                offcuts = (*offcuts, _block((start, 0, height), end - start, wide, _SCRAP))
                if help == "bridge":  # Its other end needs to be as high as the wood.
                    packing = (length + _BRIDGE - 100) if from_start else -_BRIDGE
                    offcuts = (*offcuts, _block((packing, 0, 0), 100, wide, height))
            shift = 0.0 if from_start else long - length  # The stand-in starts at zero, so a bridge to the left moves it.
            hold = find_hold(Board(long, wide, tall, "pine"), Cut("top", "start", at + shift), way)
            if hold is not None:
                return hold, wide, help, tuple(one.moved(torch.tensor((shift, 0.0, 0.0), dtype=torch.float64)) for one in offcuts), shift
    return None


def _lying(board: Board, up: str) -> PlacedBoard:
    """A board with one face up and its lowest corner at the origin."""
    turned: Tensor = torch.eye(3, dtype=torch.float64)
    for axis, angle in _TURNS[up]:
        turned = rotation(axis, angle).double() @ turned
    part = PlacedBoard(board, rotation=turned)
    return PlacedBoard(board, -part.corners.amin(-2), turned)


def _block(at: tuple[float, float, float], length: float, width: float, thickness: float) -> PlacedBoard:
    return PlacedBoard(Board(length, width, thickness, "pine"), at)
