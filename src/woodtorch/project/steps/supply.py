from __future__ import annotations

from typing import NamedTuple


class Supply(NamedTuple):
    """Something to buy that isn't wood or a wood screw, such as paint. ``amount`` is how many or how much."""

    name: str
    amount: str
    note: str = ""
