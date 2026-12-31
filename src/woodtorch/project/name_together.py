from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import groupby


def name_together(names: Sequence[str]) -> str:
    """Shorten names that differ only by a number: "plank 1 to 3" or "plank 1 and 4"."""
    if len(names) < 2:
        return "".join(names)
    found = [re.fullmatch(r"(.+) (\d+)", name) for name in names]
    if not all(found) or len({one[1] for one in found}) > 1:
        return f"{', '.join(names[:-1])} and {names[-1]}"
    numbers = sorted(int(one[2]) for one in found)
    runs = [
        [number for _, number in run]
        for _, run in groupby(enumerate(numbers), key=lambda pair: pair[1] - pair[0])
    ]
    words = []
    for run in runs:
        words += [f"{run[0]} to {run[-1]}"] if len(run) > 2 else [str(number) for number in run]
    listed = f"{', '.join(words[:-1])} and {words[-1]}" if len(words) > 1 else words[0]
    return f"{found[0][1]} {listed}"
