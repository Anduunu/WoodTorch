"""The wood and screws in someone's workshop, and how a design matches them.

Each entry says how many they ``have``. With none, it is something that they can buy.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from woodtorch.board import Board
from woodtorch.needs import Supplies

CLOSE_ENOUGH = 0.5  # Millimetres. Nobody can measure rough wood better than this.
_INCH = 25.4

# A 1x2 isn't 1 by 2 inches: that is its size before it is planed smooth. These are the
# usual sizes of dry softwood in the US, in inches. They differ elsewhere.
_PLANED = {1: 0.75, 2: 1.5, 3: 2.5, 4: 3.5, 6: 5.5, 8: 7.25, 10: 9.25, 12: 11.25}
COMMON = {
    f"{thick}x{wide}": {"thickness": round(_PLANED[thick] * _INCH, 2), "width": round(_PLANED[wide] * _INCH, 2)}
    for thick, wide in ((1, 2), (1, 3), (1, 4), (1, 6), (1, 8), (1, 10), (1, 12), (2, 2), (2, 3), (2, 4), (2, 6))
}
# Common sizes of wood screw, as thickness and length in millimetres.
COMMON_SCREWS = ((3.5, 25), (4, 30), (4, 40), (4, 50), (5, 50), (5, 60), (5, 70), (5, 80))


@dataclass(frozen=True)
class Matched:
    """How a design's wood and screws compare with what is in the workshop."""

    names: dict[str, str] = field(default_factory=dict)  # What each of its boards is called there.
    uses: Counter = field(default_factory=Counter)  # How many of each entry it needs, by name.
    owned: Supplies = field(default_factory=Supplies)
    unlisted: list[dict] = field(default_factory=list)  # What it needs that isn't there, each as plain data.


def lacking(matched: Matched, entries: Iterable[Mapping]) -> list[str]:
    """What a design needs beyond the wood and screws that someone already has."""
    have = {entry["name"]: entry["have"] for entry in entries}
    return [one["text"] for one in matched.unlisted] + [
        f"This needs {count} of “{name}”, but there {'is' if have[name] == 1 else 'are'} only {have[name]} in your workshop."
        for name, count in matched.uses.items() if count > have[name]
    ]


def make_board(entry: Mapping) -> Board:
    if entry["thickness"] > entry["width"]:
        raise ValueError("The thickness is more than the width. Swap them, because thickness is the smaller one")
    if entry["width"] > entry["length"]:
        raise ValueError("The width is more than the length. Swap them, because the grain runs along the length")
    return Board(entry["length"], entry["width"], entry["thickness"], entry["wood"])


def screws_name(length: float, diameter: float) -> str:
    return f"{diameter:g} x {length:g} mm screws"


def wood_name(entry: Mapping) -> str:
    """What someone might call some wood, such as "1x2, 1.8 m"."""
    size = next(
        (name for name, one in COMMON.items() if all(abs(one[side] - entry[side]) <= CLOSE_ENOUGH for side in one)),
        f"{entry['width']:g} x {entry['thickness']:g}",
    )
    kind = "" if entry["wood"] == "pine" else f"{entry['wood']} "
    return f"{kind}{size}, {round(entry['length'] / 1000, 2):g} m"


def wood_what(entry: Mapping) -> str:
    """Some wood by its size, whatever anyone calls it."""
    return f"{entry['wood']}, {entry['length']:g} x {entry['width']:g} x {entry['thickness']:g} mm"


def _sizes(board: Board) -> tuple[float, float, float]:
    # It doesn't matter which of a design's two smaller sizes is called the width.
    across = sorted((board.width.item(), board.thickness.item()), reverse=True)
    return board.length.item(), across[0], across[1]


def match(
    stock: Mapping[str, Board], needed: Mapping[tuple[float, float], int], wood: Iterable[Mapping], screws: Iterable[Mapping],
) -> Matched:
    """Find a design's boards and screws in the workshop. ``needed`` counts screws by diameter and length."""
    known = [(entry, _sizes(make_board(entry))) for entry in wood]
    names, uses, boards = {}, Counter(), []
    missing: Counter = Counter()
    for board_name, board in stock.items():
        sizes = _sizes(board)
        for entry, usual in known:
            if entry["wood"] == board.wood.name and all(abs(a - b) <= CLOSE_ENOUGH for a, b in zip(sizes, usual)):
                names[board_name] = entry["name"]
                if uses[entry["name"]] < entry["have"]:
                    boards.append(board_name)
                uses[entry["name"]] += 1
                break
        else:
            missing[board.wood.name, tuple(round(size, 1) for size in sizes)] += 1
    unlisted = []
    for (kind, (length, width, thickness)), count in missing.items():
        many = count > 1
        entry = {"length": length, "width": width, "thickness": thickness, "wood": kind}
        unlisted.append({
            "kind": "wood", "what": wood_what(entry), "count": count, "entry": {**entry, "name": wood_name(entry)},
            "text": f"This needs {count} {kind} board{'s' if many else ''} of {length:g} x {width:g} x {thickness:g} mm, "
            f"which {'aren' if many else 'isn'}'t in your workshop.",
        })
    in_stock = {}
    for (diameter, length), count in needed.items():
        for entry in screws:
            if abs(entry["diameter"] - diameter) <= 0.25 and abs(entry["length"] - length) <= 1:
                in_stock[diameter, length] = max(0, entry["have"] - uses[entry["name"]])
                uses[entry["name"]] += count
                break
        else:
            name = screws_name(length, diameter)
            unlisted.append({
                "kind": "screws", "what": name, "count": count, "entry": {"length": length, "diameter": diameter, "name": name},
                "text": f"This needs {count} wood screw{'s' if count > 1 else ''} of {diameter:g} x {length:g} mm, "
                f"which {'aren' if count > 1 else 'isn'}'t in your workshop.",
            })
    return Matched(names, uses, Supplies(frozenset(boards), in_stock), unlisted)
