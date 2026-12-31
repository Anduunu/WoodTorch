from __future__ import annotations

from collections.abc import Sequence


def held_together(names: Sequence[str], links: Sequence[tuple[str, str]]) -> set[str]:
    """These parts and everything already fixed to them."""
    found, waiting = set(), list(names)
    while waiting:
        name = waiting.pop()
        if name in found:
            continue
        found.add(name)
        waiting += [b if name == a else a for a, b in links if name in (a, b)]
    return found
