"""Helpers for numeric parameters, which may be plain numbers or tensors."""

from collections.abc import Callable, Iterable
from functools import wraps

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


def remembered(made_from: Callable[[object], Iterable[Tensor]]) -> Callable[[Callable], property]:
    """A property that is worked out once, for an object that never changes.

    ``made_from`` gives the tensors that it depends on. If any of them needs gradients, it is
    worked out afresh every time. Otherwise a second ``backward`` would fail, because the first
    frees what it used, and gradients would be lost if it was first used under ``no_grad``.
    """

    def decorate(work: Callable) -> property:
        name = f"_remembered_{work.__name__}"

        @wraps(work)
        def get(self):
            if torch.is_inference_mode_enabled() or any(one.requires_grad for one in made_from(self)):
                return work(self)
            memory = vars(self)
            if name not in memory:
                memory[name] = work(self)
            return memory[name]

        return property(get)

    return decorate


def require(condition: Tensor, message: str) -> None:
    """Raise ``ValueError`` unless ``condition`` holds for the whole batch."""
    if not bool(condition.all()):
        raise ValueError(message)
