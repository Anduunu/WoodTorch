from __future__ import annotations

from collections.abc import Sequence

import torch

from woodtorch.connections.advice.advice import Advice
from woodtorch.connections.advice.suitability import Suitability


def combine_glue_and_screws(glue: Advice, screws: Sequence[Advice]) -> Advice:
    """Judge a joint that is both glued and screwed.

    Any unsuitable connection makes the joint unsuitable. Otherwise the better of
    the two decides, as long as every screw is that good.
    """
    screw_rating = torch.stack(torch.broadcast_tensors(*(s.rating for s in screws))).amin(0)
    best = torch.maximum(glue.rating, screw_rating)
    unsuitable = torch.minimum(glue.rating, screw_rating) == int(Suitability.UNSUITABLE)
    rating = torch.where(unsuitable, int(Suitability.UNSUITABLE), best)
    worst = Suitability(int(rating.min()))
    worst_screw = min(screws, key=lambda s: s.worst)
    if worst is Suitability.UNSUITABLE:
        culprit = min((glue, worst_screw), key=lambda advice: advice.worst)
        return Advice(rating, culprit.reason, culprit.fix)
    if worst is Suitability.WEAK:
        return Advice(rating, f"{glue.reason} {worst_screw.reason}", glue.fix)
    if glue.worst is Suitability.GOOD:
        return Advice(rating, "The glue holds this joint. The screws clamp it while the glue dries.")
    if worst_screw.worst is Suitability.GOOD:
        return Advice(rating, "The screws hold this joint. The glue adds little.")
    return Advice(rating, "Between them, the glue and screws suit this joint.")
