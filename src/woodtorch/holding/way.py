from __future__ import annotations

from dataclasses import dataclass

from woodtorch.tools import Clamp, Workbench


@dataclass(frozen=True)
class Way:
    """A bench and two clamps to hold wood with. Without clamps, the bench's own jaws do it."""

    bench: Workbench
    clamps: tuple[Clamp, ...] = ()
