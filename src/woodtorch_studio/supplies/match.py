from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping

from woodtorch.board import Board
from woodtorch.needs import Supplies
from woodtorch_studio.supplies._sizes import _sizes
from woodtorch_studio.supplies.close_enough import CLOSE_ENOUGH
from woodtorch_studio.supplies.make_board import make_board
from woodtorch_studio.supplies.matched import Matched
from woodtorch_studio.supplies.screws_name import screws_name
from woodtorch_studio.supplies.wood_name import wood_name
from woodtorch_studio.supplies.wood_what import wood_what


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
