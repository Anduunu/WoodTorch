from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from woodtorch.jobs.act import Act
from woodtorch.jobs.fixing import Fixing
from woodtorch.jobs.kit import Kit
from woodtorch.jobs.picture import Picture
from woodtorch.jobs.spot import Spot
from woodtorch.jobs.technique import Technique


@dataclass(frozen=True, eq=False)
class Bore(Act):
    """Make holes. ``sizes`` is the diameter and depth of each part of one, in the order to drill it.

    The depth is from the surface, and ``None`` goes right through. ``sink`` is for a screw whose head lies flush.
    """

    sizes: tuple[tuple[float, float | None], ...] = ()
    sink: bool = False

    @classmethod
    def at(
        cls, verb: str, says: str, picture: Picture, holes: Sequence[Fixing], sizes: Sequence[tuple[float, float | None]], *, sink: bool = False, also: Sequence[str] = (),
    ) -> Bore:
        """Make a hole for each of these, with the drill drawn at the first and the others marked."""
        first = holes[0]
        drill = Spot(first.head, away=tuple(-one for one in first.into))
        picture = replace(picture, spots={"drill": drill}, marks=tuple(one.head for one in holes[1:]))
        return cls(verb, says, picture, tuple(sizes), sink, also=tuple(also))

    def how(self, kit: Kit) -> Sequence[tuple[tuple[str, ...], str]]:
        words, deep = [], False
        for index, (diameter, depth) in enumerate(self.sizes):
            where = "right through, into a scrap" if depth is None else f"{depth:g} mm deep"
            words.append(f"Drill {diameter:g} mm, {where}." if index == 0 else f"Open up the first {depth:g} mm to {diameter:g} mm." if depth else f"Then {diameter:g} mm, {where}.")
            deep = deep or (index == 0 and depth is not None)
        if deep:
            words.append("A flag of tape on the bit shows when to stop.")
        if self.sink:
            words.append("Countersink it until the screw's head lies flush.")
        return [(("drill", "bits"), " ".join(words))]

    def techniques(self, kit: Kit) -> Sequence[Technique]:
        largest = max((diameter for diameter, _ in self.sizes), default=0.0)
        lacks = ("bits",) if "bits" in kit and kit["bits"].largest < largest else ()
        return [Technique(one.moves, lacks) for one in super().techniques(kit)]
