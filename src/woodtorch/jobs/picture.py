from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from torch import Tensor

from woodtorch.holding import Steady
from woodtorch.jobs.point import Point
from woodtorch.jobs.spot import Spot
from woodtorch.placement import PlacedBoard


@dataclass(frozen=True, eq=False)
class Picture:
    """What a picture shows. It is plain data, so that nothing is drawn until somebody wants the booklet.

    ``busy`` and ``also`` name parts of the project. The busy ones are what the step is about. ``boards`` are
    other pieces of wood, such as one that isn't in its place yet. ``turn`` rotates it all, notes
    included, so that a frame can be shown lying on a bench.
    """

    busy: tuple[str, ...] = ()
    also: tuple[str, ...] = ()
    boards: Mapping[str, PlacedBoard] = field(default_factory=dict)
    steady: Steady | None = None  # A bench, and what holds the wood on it.
    turn: Tensor | None = None
    apart: Mapping[str, Point] = field(default_factory=dict)  # How far parts are from their places, each with an arrow.
    marks: tuple[Point, ...] = ()
    lines: tuple[tuple[Point, Point], ...] = ()  # Drawn in red pencil.
    arrows: tuple[tuple[Point, Point], ...] = ()
    measures: tuple[tuple[Point, Point, Point, str], ...] = ()  # From, to, which side to write it, and what.
    screws: tuple[tuple[Point, Point, float, float], ...] = ()  # The head, which way it goes, its diameter and its length.
    pegs: tuple[tuple[Point, Point, float, float], ...] = ()
    spots: Mapping[str, Spot] = field(default_factory=dict)  # Where each tool goes, by its name in the kit.
    grips: tuple[tuple[Point, Point, Point], ...] = ()  # Where each clamp's upper and lower jaw press, and which way its arm reaches.
    focus: tuple[Point, ...] = ()
