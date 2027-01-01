from __future__ import annotations

from dataclasses import dataclass

from woodtorch.jobs.act import Act


@dataclass(frozen=True, eq=False)
class RepeatCuts(Act):
    """Make more pieces that match the first, which is the pattern.

    ``through`` is whether every cut goes right through. ``lengths`` are the pieces' lengths, because a mitre saw can't hold
    a short one: it would be thrown if it were trapped against a stop.
    """

    through: bool = True
    lengths: tuple[float, ...] = ()

    def how(self, kit):
        # They are held as the first was. A bench may have done that without any clamps, but only if there are none.
        by_hand = ("pencil", "saw", *(["clamp"] if "clamp" in kit else [])), "Mark each one from the pattern, not with the tape: push both against a stop so that their ends are flush, and draw round it. Then saw as before."
        stopped = ("mitre_saw",), "Clamp an offcut to the saw's fence as a stop, where the pattern's end comes. Each piece then matches it without any marking."
        held = kit["mitre_saw"].shortest_held if "mitre_saw" in kit else 0.0
        short = [length for length in self.lengths if length < held]
        if not self.through or (short and len(short) == len(self.lengths)):
            return [by_hand]
        if short:
            stopped = ("mitre_saw", *by_hand[0]), f"{stopped[1]} Mark any piece shorter than {held:g} mm and saw it by hand instead, because this saw can't hold it."
        return [stopped, by_hand]
