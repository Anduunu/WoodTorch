from __future__ import annotations

from collections.abc import Iterable, Mapping

from woodtorch.cutting_list._fit import _fit
from woodtorch.cutting_list._orders import _orders
from woodtorch.cutting_list.bar import Bar
from woodtorch.cutting_list.section import Section
from woodtorch.cutting_list.section_cuts import SectionCuts


def plan_cuts(sections: Iterable[Section], bought: Mapping[str, float], *, kerf: float, trim: float = 0.0) -> list[SectionCuts]:
    """Plan which lengths to cut everything from, one section at a time, with the offcuts first.

    ``bought`` is how long each kind of wood is when it is bought. ``kerf`` is what each cut turns into
    sawdust, and ``trim`` is what squaring the end of a new length wastes. All are in millimetres.

    Each section starts as few new lengths as it can. Of the ways that do, it keeps the one that leaves
    the longest offcuts, because those are the most use later.
    """
    left: dict[str, list[float]] = {wood: [] for wood in bought}
    plans = []
    for section in sections:
        whole, before = bought[section.wood], left[section.wood]
        longest = max(batch.length for batch in section.batches)
        if longest > whole - trim:
            raise ValueError(
                f"The longest piece for {section.name!r} is {longest:g} mm, but only {whole - trim:g} mm of each {whole:g} mm length "
                "can be used. Buy longer lengths, or make the design smaller"
            )
        batches = sorted(section.batches, key=lambda batch: -batch.length)
        best = None
        for order in _orders(len(batches)):
            taken, have = _fit([batches[i] for i in order], before, whole - trim, kerf)
            score = sum(size * size for size in have)
            if best is None or len(have) < len(best[1]) or (len(have) == len(best[1]) and score > best[2] + 0.5):
                best = taken, have, score
        taken, have, _ = best
        bars = tuple(
            Bar(
                i + 1, round(whole - before[i], 1) if i < len(before) else 0.0,
                tuple(sorted(((name, length) for where, name, length in taken if where == i), key=lambda piece: -piece[1])),
                round(have[i], 1),
            )
            for i in sorted({where for where, _, _ in taken})
        )
        left[section.wood] = have
        plans.append(SectionCuts(section, bars))
    return plans
