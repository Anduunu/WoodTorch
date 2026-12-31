from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    run: Callable
    description: str
    schema: dict
    read_only: bool
    for_ai: bool
    from_sketch: bool  # AIs may only use it to make a sketch that the person has chosen.
