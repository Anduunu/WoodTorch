from collections.abc import Callable, Iterable
from functools import wraps

import torch
from torch import Tensor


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
