from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.world.solids.solid import Solid


def overlap(a: Solid, b: Solid) -> Tensor:
    """How far two solids pass through each other, in mm, for each batch item.

    This is the shortest move that would separate them. Zero means that they touch, and
    less than zero that there is a gap.
    """
    # Two such solids are apart if they are apart along a face's normal, or along a
    # direction square to an edge of each.
    pairs = torch.broadcast_tensors(a.directions.unsqueeze(-2), b.directions.unsqueeze(-3))
    crossed = torch.linalg.cross(*pairs, dim=-1)
    crossed = crossed.flatten(-3, -2)
    usable = (crossed * crossed).sum(-1) > 1e-10
    # Swap in a safe direction first, so that parallel edges can't produce NaN gradients.
    crossed = torch.where(usable.unsqueeze(-1), crossed, torch.ones_like(crossed))
    crossed = torch.nn.functional.normalize(crossed, dim=-1)

    def shared(axes: Tensor) -> Tensor:
        spans_a, spans_b = a.corners @ axes.mT, b.corners @ axes.mT
        first_end = torch.minimum(spans_a.amax(-2), spans_b.amax(-2))
        return first_end - torch.maximum(spans_a.amin(-2), spans_b.amin(-2))

    between_edges = shared(crossed)
    between_edges = torch.where(usable, between_edges, torch.full_like(between_edges, torch.inf))
    everything = (shared(a.normals), shared(b.normals), between_edges)
    return torch.stack([one.amin(-1) for one in everything]).amin(0)
