from __future__ import annotations

from collections.abc import Mapping

from woodtorch.board import Board


def make_board(entry: Mapping) -> Board:
    if entry["thickness"] > entry["width"]:
        raise ValueError("The thickness is more than the width. Swap them, because thickness is the smaller one")
    if entry["width"] > entry["length"]:
        raise ValueError("The width is more than the length. Swap them, because the grain runs along the length")
    return Board(entry["length"], entry["width"], entry["thickness"], entry["wood"])
