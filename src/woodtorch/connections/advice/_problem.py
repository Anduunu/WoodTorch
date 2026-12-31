from __future__ import annotations

from typing import NamedTuple

from torch import Tensor

from woodtorch.connections.advice.suitability import Suitability


class _Problem(NamedTuple):
    found: Tensor
    rating: Suitability
    reason: str
    fix: str
