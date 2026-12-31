from __future__ import annotations

import torch
from torch import Tensor


def cot_degrees(angle: Tensor) -> Tensor:
    radians = torch.deg2rad(angle)
    return torch.cos(radians) / torch.sin(radians)
