from __future__ import annotations

import ast
from collections.abc import Mapping

from torch import Tensor

from woodtorch._tensors import as_tensors, require
from woodtorch.plan.formulas._work_out import _work_out

_LONGEST_FORMULA = 300


def evaluate(value: float | str | Tensor, sizes: Mapping[str, Tensor]) -> Tensor:
    """Work out a number or formula. Only arithmetic is allowed, so it is safe to use on
    text from anyone."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Tensor)):
        raise ValueError(f"Expected a number or a formula, not {value!r}")
    if not isinstance(value, str):
        (result,) = as_tensors(value)
    else:
        if len(value) > _LONGEST_FORMULA:
            raise ValueError("This formula is too long. Split it up using named sizes")
        try:
            tree = ast.parse(value.strip(), mode="eval").body
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            raise ValueError(f"Can't read the formula {value!r}") from None
        result = _work_out(tree, sizes, value)
    require(result.isfinite(), f"{value!r} doesn't give a sensible number")
    return result
