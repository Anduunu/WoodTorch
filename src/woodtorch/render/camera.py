from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from woodtorch.mesh import vector

TOWARDS_VIEWER = (-0.7, -1.0, 0.85)  # From the front, a little to the left and above.


class Camera:
    """A view with no perspective, framed to fit some points."""

    def __init__(
        self,
        focus: Tensor,
        width: int,
        height: int,
        *,
        margin: float = 30,
        smallest: float = 150,
        towards: Sequence[float] = TOWARDS_VIEWER,
    ) -> None:
        self.width, self.height = width, height
        self.towards = vector(*towards) / vector(*towards).norm()
        up = vector(0, 0, 1) - self.towards[2] * self.towards
        self.up = up / up.norm()
        self.right = torch.linalg.cross(self.up, self.towards)
        flat = torch.stack((focus @ self.right, focus @ self.up), -1)
        low, high = flat.amin(0), flat.amax(0)
        size = (high - low).clamp(min=smallest)
        self.scale = min(
            (width - 2 * margin) / size[0].item(), (height - 2 * margin) / size[1].item()
        )
        self._middle = (low + high) / 2

    def flatten(self, points: Tensor) -> Tensor:
        """Page positions, with y downwards."""
        x = (points @ self.right - self._middle[0]) * self.scale + self.width / 2
        y = self.height / 2 - (points @ self.up - self._middle[1]) * self.scale
        return torch.stack((x, y), -1)

    def spot(self, point: Tensor) -> tuple[float, float]:
        x, y = self.flatten(point).tolist()
        return x, y

    def rays(self, x: Tensor, y: Tensor) -> Tensor:
        """A point in space behind each page position, level with the origin."""
        across = (x - self.width / 2) / self.scale + self._middle[0]
        up = (self.height / 2 - y) / self.scale + self._middle[1]
        return across[..., None] * self.right + up[..., None] * self.up
