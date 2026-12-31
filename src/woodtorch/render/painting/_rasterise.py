from __future__ import annotations

import math

import torch
from torch import Tensor

from woodtorch.render.camera import Camera


def _rasterise(camera: Camera, triangles: Tensor, zoom: int) -> Tensor:
    """The index of the nearest triangle at each pixel, or -1."""
    width, height = camera.width * zoom, camera.height * zoom
    flat = camera.flatten(triangles) * zoom
    depth = triangles @ camera.towards
    x, y = flat[..., 0], flat[..., 1]

    # Depth across a triangle is d0 + a (x - x0) + b (y - y0).
    ax, ay = x[:, 1] - x[:, 0], y[:, 1] - y[:, 0]
    bx, by = x[:, 2] - x[:, 0], y[:, 2] - y[:, 0]
    ad, bd = depth[:, 1] - depth[:, 0], depth[:, 2] - depth[:, 0]
    area = ax * by - bx * ay
    flat_on = area.abs() > 1e-9
    safe = torch.where(flat_on, area, torch.ones_like(area))
    slope_x, slope_y = (ad * by - bd * ay) / safe, (bd * ax - ad * bx) / safe

    # Split triangles into rows, and rows into pixels.
    first = torch.ceil(y.amin(1) - 0.5).clamp(0, height).long()
    last = torch.ceil(y.amax(1) - 0.5).clamp(0, height).long()
    rows = torch.where(flat_on, last - first, torch.zeros_like(first))
    owner = torch.arange(len(triangles)).repeat_interleave(rows)
    starts = torch.cumsum(rows, 0) - rows
    row = first[owner] + torch.arange(len(owner)) - starts[owner]
    centre = row + 0.5
    left = torch.full_like(centre, math.inf)
    right = torch.full_like(centre, -math.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        yi, yj, xi, xj = y[owner, i], y[owner, j], x[owner, i], x[owner, j]
        crosses = (yi <= centre) != (yj <= centre)
        gap = torch.where(crosses, yj - yi, torch.ones_like(yi))
        at = xi + (centre - yi) / gap * (xj - xi)
        left = torch.where(crosses, torch.minimum(left, at), left)
        right = torch.where(crosses, torch.maximum(right, at), right)
    hit = left <= right
    owner, row, left, right = owner[hit], row[hit], left[hit], right[hit]
    begin = torch.ceil(left - 0.5).clamp(0, width).long()
    count = torch.ceil(right - 0.5).clamp(0, width).long() - begin
    piece = torch.arange(len(owner)).repeat_interleave(count)
    starts = torch.cumsum(count, 0) - count
    column = begin[piece] + torch.arange(len(piece)) - starts[piece]
    owner, row = owner[piece], row[piece]
    pixel = row * width + column
    near = (
        depth[owner, 0]
        + slope_x[owner] * (column + 0.5 - x[owner, 0])
        + slope_y[owner] * (row + 0.5 - y[owner, 0])
    )
    nearest = torch.full((width * height,), -math.inf, dtype=torch.float64)
    nearest.scatter_reduce_(0, pixel, near, "amax")
    front = near >= nearest[pixel] - 1e-7
    winner = torch.full((width * height,), -1, dtype=torch.long)
    winner.scatter_reduce_(0, pixel[front], owner[front], "amax")
    return winner.view(height, width)
