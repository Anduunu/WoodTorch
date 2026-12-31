from __future__ import annotations

from woodtorch.cuts import Cut


def nowhere_to_hold(cut: Cut) -> str:
    """What is wrong when nothing can hold the wood for a cut, and what to do instead."""
    if cut.into not in ("top", "bottom"):
        return (
            f"This cut goes right through from the {cut.into}, which leaves nothing below it to hold the wood by. "
            "Buy wood that is already the right size"
        )
    larger = "wider" if cut.measured_from in ("reference_edge", "far_edge") else "longer"
    return (
        "There is too little wood to hold for this cut. It must be held in two places on the same side of the line, "
        f"clear of the saw, or it will move. Cut the piece from a {larger} board"
    )
