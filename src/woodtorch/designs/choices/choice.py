from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Choice:
    """Something to choose about a design. ``text`` is what to call it, in a few words. ``names`` are the sizes that it sets."""

    text: str

    @property
    def names(self) -> tuple[str, ...]:
        raise NotImplementedError
