from torch import Tensor


def _mm(value: Tensor) -> str:
    """A size in words, for advice and errors."""
    return f"{round(value.item(), 1):g} mm"
