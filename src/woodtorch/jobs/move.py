from __future__ import annotations

from dataclasses import dataclass

from woodtorch.jobs.picture import Picture


@dataclass(frozen=True, eq=False)
class Move:
    """One small thing to do with the tools of a technique."""

    verb: str
    says: str
    picture: Picture
    tools: tuple[str, ...] = ()
