from __future__ import annotations

from collections.abc import Sequence

from woodtorch.cutting_list.batch import Batch


def _fit(batches: Sequence[Batch], left: Sequence[float], new: float, kerf: float) -> tuple[list[tuple[int, str, float]], list[float]]:
    """Cut each piece from the shortest offcut that is long enough, or else from a new length.

    ``left`` is what remains of each length so far. Gives which length each piece comes from, and what
    then remains of them all.
    """
    have, taken = list(left), []
    for name, count, length in batches:
        for _ in range(count):
            fits = [i for i, size in enumerate(have) if size + 1e-6 >= length]
            if fits:
                chosen = min(fits, key=lambda i: have[i])
            else:
                chosen = len(have)
                have.append(new)
            taken.append((chosen, name, length))
            have[chosen] = max(0.0, have[chosen] - length - kerf)
    return taken, have
