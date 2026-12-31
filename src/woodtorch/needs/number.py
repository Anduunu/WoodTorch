from __future__ import annotations

from torch import Tensor


def number(value: Tensor | float) -> float:
    if isinstance(value, Tensor):
        if value.numel() != 1:
            raise ValueError("Instructions need one design, not a batch. Choose one first")
        return value.item()
    return float(value)
