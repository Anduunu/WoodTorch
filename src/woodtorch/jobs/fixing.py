from __future__ import annotations

from typing import NamedTuple

from woodtorch.jobs.point import Point


class Fixing(NamedTuple):
    """A screw or a peg: where its head is, which way it goes, its diameter and its length."""

    head: Point
    into: Point
    diameter: float
    length: float
