from __future__ import annotations

from dataclasses import dataclass

from woodtorch.jobs.point import Point


@dataclass(frozen=True)
class Spot:
    """Where to draw a tool: its working point, which way is away from the wood, and which way it lies or moves."""

    point: Point
    away: Point = (0.0, 0.0, 1.0)
    along: Point = (1.0, 0.0, 0.0)
