from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Supplies:
    """What someone already has, so that they needn't buy it.

    ``boards`` holds names from the project's ``stock``. ``screws`` says how many they have
    of each diameter and length, such as ``{(4, 40): 25}``.
    """

    boards: Collection[str] = ()
    screws: Mapping[tuple[float, float], int] = field(default_factory=dict)
