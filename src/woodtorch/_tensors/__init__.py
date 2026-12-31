"""Helpers for numeric parameters, which may be plain numbers or tensors."""

from woodtorch._tensors.as_tensors import as_tensors
from woodtorch._tensors.number import Number
from woodtorch._tensors.remembered import remembered
from woodtorch._tensors.require import require

__all__ = [
    "Number",
    "as_tensors",
    "remembered",
    "require",
]
