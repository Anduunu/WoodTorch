from __future__ import annotations

from collections.abc import Mapping, Sequence

from torch import Tensor

from woodtorch.plan.formulas.evaluate import evaluate


class _Reader:
    """Reads one entry of a plan, and says which one it was if something is wrong."""

    def __init__(self, entry: object, where: str, sizes: Mapping[str, Tensor], fields: Sequence[str]) -> None:
        if not isinstance(entry, Mapping):
            raise ValueError(f"{where} must be a set of named values")
        unknown = [key for key in entry if key not in fields]
        if unknown:
            raise ValueError(f"{where} has an unknown field {unknown[0]!r}. Use: {', '.join(fields)}")
        self.entry, self.where, self.sizes = entry, where, sizes

    def __enter__(self) -> _Reader:
        return self

    def __exit__(self, kind, error, trace) -> None:
        if isinstance(error, ValueError):
            raise ValueError(f"{self.where}: {error}") from error

    def text(self, key: str, default: str | None = None) -> str:
        value = self.entry.get(key, default)
        if not isinstance(value, str) or not (value or default == ""):
            raise ValueError(f"{key!r} must be some text")
        return value

    def number(self, key: str, default: float | None = None) -> Tensor:
        value = self.entry.get(key, default)
        if value is None:
            raise ValueError(f"{key!r} is missing")
        return evaluate(value, self.sizes)

    def point(self, value: object) -> list[Tensor]:
        if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != 3:
            raise ValueError("A position needs three numbers: x, y and z")
        return [evaluate(one, self.sizes) for one in value]

    def whole(self, key: str, default: int | None = None) -> int:
        value = self.entry.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100:
            raise ValueError(f"{key!r} must be a whole number from 1 to 100")
        return value

    def flag(self, key: str) -> bool:
        value = self.entry.get(key, False)
        if not isinstance(value, bool):
            raise ValueError(f"{key!r} must be true or false")
        return value
