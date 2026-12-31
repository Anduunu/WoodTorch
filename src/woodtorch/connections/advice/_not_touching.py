from __future__ import annotations

from woodtorch.connections.advice._problem import _Problem
from woodtorch.connections.advice.suitability import Suitability
from woodtorch.placement import Face, touching


def _not_touching(a: Face, b: Face) -> _Problem:
    return _Problem(
        ~touching(a, b),
        Suitability.UNSUITABLE,
        "These faces don't sit flat against each other.",
        "Move the boards so that the two faces meet with no gap.",
    )
