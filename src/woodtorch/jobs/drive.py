from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from woodtorch.jobs.act import Act
from woodtorch.jobs.fixing import Fixing
from woodtorch.jobs.picture import Picture

_LONG = 30.0  # Hard work by hand from here.


@dataclass(frozen=True, eq=False)
class Drive(Act):
    """Put screws in. ``screws`` has each size used, as its diameter, length and how many."""

    screws: tuple[tuple[float, float, int], ...] = ()

    @classmethod
    def at(cls, verb: str, says: str, picture: Picture, screws: Sequence[Fixing], *, count: int | None = None, also: Sequence[str] = ()) -> Drive:
        """Put in these screws, which are alike, with each drawn on its way in. ``count`` is how many it uses, if the step is done more than once."""
        out = tuple((tuple(h - i * one.length * 0.7 for h, i in zip(one.head, one.into)), *one[1:]) for one in screws)
        size = screws[0].diameter, screws[0].length, len(screws) if count is None else count
        return cls(verb, says, replace(picture, screws=out), (size,), also=tuple(also))

    def how(self, kit):
        by_hand = ("screwdriver",), "Drive the screws by hand until their heads lie flush."
        powered = ("driver",), "Drive the screws with the drill-driver. Set its clutch low, so that it stops when their heads lie flush."
        longest = max((length for _, length, _ in self.screws), default=0.0)
        return [powered, by_hand] if longest >= _LONG else [by_hand, powered]
