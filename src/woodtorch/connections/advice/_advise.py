from __future__ import annotations

from collections.abc import Sequence

import torch

from woodtorch.connections.advice._problem import _Problem
from woodtorch.connections.advice.advice import Advice
from woodtorch.connections.advice.suitability import Suitability


def _advise(problems: Sequence[_Problem], good_reason: str) -> Advice:
    """Rate each batch item by its worst problem. Earlier problems are reported first."""
    ratings = [
        torch.where(p.found, int(p.rating), int(Suitability.GOOD)) for p in problems
    ]
    rating = torch.stack(torch.broadcast_tensors(*ratings)).amin(0)
    worst = int(rating.min())
    for problem in problems:
        if problem.rating == worst and bool(problem.found.any()):
            return Advice(rating, problem.reason, problem.fix)
    return Advice(rating, good_reason)
