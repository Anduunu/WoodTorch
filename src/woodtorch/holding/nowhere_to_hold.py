from __future__ import annotations

from woodtorch.cuts import Cut


def nowhere_to_hold(cut: Cut) -> str:
    """What is wrong when nothing can hold the wood for a cut, and what to do instead."""
    if cut.depth is not None and cut.into in ("start", "end"):
        return (
            "This board can't stand up firmly enough to saw into its end. It needs the jaws of a folding workbench. It also "
            "wobbles if the cut is deep and the wood is thin, and won't fit if it is longer than the bench is high. Use thicker wood "
            "or a shorter lap, or cut the board shorter first"
        )
    if cut.depth is not None and cut.into not in ("top", "bottom"):
        return (
            f"WoodTorch can't work out how to hold a board on its edge yet, for a cut into the {cut.into}. Cut into the top or "
            "bottom instead"
        )
    if cut.into not in ("top", "bottom"):
        return (
            f"This cut goes right through from the {cut.into}, which leaves nothing below it to hold the wood by. "
            "Buy wood that is already the right size"
        )
    larger = "wider" if cut.direction == "along" else "longer"
    return (
        "There is too little wood to hold for this cut. It must be held in two places on the same side of the line, "
        f"clear of the saw, or it will move. Cut the piece from a {larger} board"
    )
