"""Helpers for numeric parameters, which may be plain numbers or tensors."""

import torch
from torch import Tensor

Number = float | Tensor


def as_tensors(*values: Number, like: Tensor | None = None) -> tuple[Tensor, ...]:
    """Convert values to floating-point tensors.

    Floating-point tensors are returned unchanged. Everything else takes its
    dtype and device from ``like``, then from the first floating-point tensor in
    ``values``, and otherwise becomes float64 on the CPU.
    """
    if like is None:
        floating = (v for v in values if isinstance(v, Tensor) and v.is_floating_point())
        like = next(floating, torch.empty(0, dtype=torch.float64, device="cpu"))
    return tuple(
        v
        if isinstance(v, Tensor) and v.is_floating_point()
        else torch.as_tensor(v, dtype=like.dtype, device=like.device)
        for v in values
    )


def require(condition: Tensor, message: str) -> None:
    """Raise ``ValueError`` unless ``condition`` holds for the whole batch."""
    if not bool(condition.all()):
        raise ValueError(message)
