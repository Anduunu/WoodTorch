from __future__ import annotations

import ast
import operator
from collections.abc import Mapping

from torch import Tensor

from woodtorch._tensors import as_tensors
from woodtorch.plan.formulas.functions import FUNCTIONS

_SUMS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _work_out(node: ast.AST, sizes: Mapping[str, Tensor], text: str) -> Tensor:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return as_tensors(float(node.value))[0]
    if isinstance(node, ast.Name):
        if node.id not in sizes:
            known = ", ".join(sizes) or "none yet"
            raise ValueError(f"There is no size called {node.id!r} in {text!r}. Sizes so far: {known}")
        return sizes[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SUMS:
        return _SUMS[type(node.op)](_work_out(node.left, sizes, text), _work_out(node.right, sizes, text))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SUMS:
        return _SUMS[type(node.op)](_work_out(node.operand, sizes, text))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if node.func.id in FUNCTIONS:
            values = [_work_out(argument, sizes, text) for argument in node.args]
            try:
                return FUNCTIONS[node.func.id](*values)
            except TypeError:
                raise ValueError(f"{node.func.id} has the wrong number of values in {text!r}") from None
    raise ValueError(
        f"Can't work out {text!r}. Use numbers, sizes, + - * / and: {', '.join(FUNCTIONS)}"
    )
