from __future__ import annotations

from collections.abc import Sequence

from woodtorch.guides.workshop import Workshop


def _letters(shop: Workshop, names: Sequence[str]) -> str:
    return " and ".join(dict.fromkeys(shop.letter(n) for n in names))
