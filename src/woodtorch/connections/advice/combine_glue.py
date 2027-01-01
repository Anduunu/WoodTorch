from __future__ import annotations

from collections.abc import Sequence

import torch

from woodtorch.connections.advice.advice import Advice
from woodtorch.connections.advice.suitability import Suitability


def combine_glue(faces: Sequence[Advice]) -> Advice:
    """Judge two boards that are glued at several pairs of faces.

    The best pair decides, because that is what holds them. A weak pair, such as the end grain of
    a half-lap's shoulder, doesn't make the others any worse. How big each pair is isn't considered.
    """
    if not faces:
        raise ValueError("Give the advice for at least one pair of faces")
    if len(faces) == 1:
        return faces[0]
    rating = torch.stack(torch.broadcast_tensors(*(advice.rating for advice in faces))).amax(0)
    worst = Suitability(int(rating.min()))
    if worst is not Suitability.GOOD:
        # Explain the pair that comes closest to holding them.
        best = max(faces, key=lambda advice: advice.worst)
        return Advice(rating, best.reason, best.fix)
    if all(advice.worst is Suitability.GOOD for advice in faces):
        return Advice(rating, "Every pair of faces is long grain, which wood glue holds well.")
    return Advice(rating, "The long-grain faces hold this joint. Glue the end grain too, but it adds little.")
