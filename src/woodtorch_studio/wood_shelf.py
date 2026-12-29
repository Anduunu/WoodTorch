"""The wood that someone can buy, and how a design's boards match it."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping

from woodtorch.board import Board

CLOSE_ENOUGH = 0.5  # Millimetres. Nobody can measure rough wood better than this.
_INCH = 25.4

# A 1x2 isn't 1 by 2 inches: that is its size before it is planed smooth. These are the
# usual sizes of dry softwood in the US, in inches. They differ elsewhere.
_PLANED = {1: 0.75, 2: 1.5, 3: 2.5, 4: 3.5, 6: 5.5, 8: 7.25, 10: 9.25, 12: 11.25}
COMMON = {
    f"{thick}x{wide}": {"thickness": round(_PLANED[thick] * _INCH, 2), "width": round(_PLANED[wide] * _INCH, 2)}
    for thick, wide in ((1, 2), (1, 3), (1, 4), (1, 6), (1, 8), (1, 10), (1, 12), (2, 2), (2, 3), (2, 4), (2, 6))
}


def make_board(entry: Mapping) -> Board:
    if entry["thickness"] > entry["width"]:
        raise ValueError("The thickness is more than the width. Swap them, because thickness is the smaller one")
    if entry["width"] > entry["length"]:
        raise ValueError("The width is more than the length. Swap them, because the grain runs along the length")
    return Board(entry["length"], entry["width"], entry["thickness"], entry["wood"])


def _sizes(board: Board) -> tuple[float, float, float]:
    # It doesn't matter which of a design's two smaller sizes is called the width.
    across = sorted((board.width.item(), board.thickness.item()), reverse=True)
    return board.length.item(), across[0], across[1]


def match(stock: Mapping[str, Board], shelf: Iterable[Mapping]) -> tuple[dict[str, str], list[str]]:
    """Find each of a design's boards on the shelf.

    Returns what each board is called there, and advice about any that aren't. An empty
    shelf means that nobody has said what they can buy, so any board will do.
    """
    known = [(entry["name"], entry["wood"], _sizes(make_board(entry))) for entry in shelf]
    names: dict[str, str] = {}
    missing: Counter = Counter()
    for board_name, board in stock.items():
        sizes = _sizes(board)
        for name, wood, usual in known:
            if wood == board.wood.name and all(abs(a - b) <= CLOSE_ENOUGH for a, b in zip(sizes, usual)):
                names[board_name] = name
                break
        else:
            missing[board.wood.name, " x ".join(f"{size:g}" for size in (round(s, 1) for s in sizes))] += 1
    if not known:
        return {}, []
    return names, [
        f"This needs {count} {wood} board{'s' if count > 1 else ''} of {size} mm, which "
        f"{'aren' if count > 1 else 'isn'}'t on your wood list. Change the design to use what you have listed, or add this size."
        for (wood, size), count in missing.items()
    ]
