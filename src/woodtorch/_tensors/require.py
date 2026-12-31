from torch import Tensor


def require(condition: Tensor, message: str) -> None:
    """Raise ``ValueError`` unless ``condition`` holds for the whole batch."""
    if not bool(condition.all()):
        raise ValueError(message)
