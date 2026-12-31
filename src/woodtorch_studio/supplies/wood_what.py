from __future__ import annotations

from collections.abc import Mapping


def wood_what(entry: Mapping) -> str:
    """Some wood by its size, whatever anyone calls it."""
    return f"{entry['wood']}, {entry['length']:g} x {entry['width']:g} x {entry['thickness']:g} mm"
