from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from woodtorch.board import Board
from woodtorch.cutting_list import SectionCuts
from woodtorch.jobs import Kit, Measure, Picture, RepeatCuts, SawAcross
from woodtorch.placement import PlacedBoard
from woodtorch.project.steps.task import Task


def cutting_task(
    name: str, title: str, cuts: SectionCuts, kit: Kit, *, whole: Board, called: str, kerf: float, makes: Sequence[str] = (), first: str = "", note: str = "",
) -> Task:
    """A step that cuts everything one section needs, from the lengths that the cutting list chose.

    ``whole`` is a length as it is bought, and ``called`` the name of that wood in the project's stock. ``first`` is the piece to
    measure and try before the others. Every cut is checked, so this raises ``ValueError`` if one leaves too little to hold.
    The shortest pieces of each length are cut first, because the wood is then long enough to hold for the last one.
    """
    rows, shown = [], None
    for bar in cuts.bars:
        pieces = sorted(bar.pieces, key=lambda piece: (piece[0] != first, piece[1]))
        remaining = bar.left + sum(size + kerf for _, size in pieces)
        for piece, size in pieces:
            board = Board(remaining, whole.width, whole.thickness, whole.wood)
            if remaining - size >= kerf:  # Otherwise it is all used, so there is nothing to saw off.
                job = SawAcross(board, size, f"the {piece.split(',')[0].lower()}")
                job.techniques(kit)
                if shown is None or (piece == first and shown[0] != first):
                    shown = piece, job
            remaining -= size + kerf
        counted = Counter(pieces)
        listed = ", ".join(f"{count} × {piece} {size:g} mm" for (piece, size), count in counted.items())
        over = f". Keep the {bar.left:.0f} mm left" if bar.left >= 60 else ""
        rows.append((f"Length {bar.number}" + (" (new)" if bar.is_new else " (offcut)"), listed + over))
    count = sum(batch.count for batch in cuts.section.batches)
    every = sorted({(batch.name, batch.length) for batch in cuts.section.batches}, key=lambda one: -one[1])
    gap, thick = whole.width.item() + 30, whole.thickness.item()
    spaced = [PlacedBoard(Board(size, whole.width, whole.thickness, whole.wood), (0, -i * gap, 0)) for i, (_, size) in enumerate(every)]
    picture = Picture(
        boards={" " * i: part for i, part in enumerate(spaced)},
        measures=tuple(((0.0, -i * gap, thick), (size, -i * gap, thick), (0.0, -1.0, 0.0), f"{size:g} mm") for i, (_, size) in enumerate(every)),
    )
    jobs = [shown[1]] if shown is not None else []
    if count > 1:
        jobs.append(RepeatCuts("Saw the rest", "Cut everything in the list above. Measure one of each kind and check it, then use it as the pattern for the others.", picture, lengths=tuple(size for _, size in every)))
    numbers = "Number each length in pencil as you start it, and square its end first." if cuts.new_bars else "These all come from offcuts, so nothing new is started."
    return Task(
        name, title, tuple(jobs), Measure("Check", "Every end is square, and each piece is the length in the list.", picture), makes=tuple(makes),
        stock=tuple(f"{called} {bar.number}" for bar in cuts.bars), table=tuple(rows), cuts=cuts.section.batches, note=" ".join(filter(None, (numbers, note))),
    )
